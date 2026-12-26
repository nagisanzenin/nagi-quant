"""E20 Pipeline: Causal Canary (Step 0), On-Policy T=0.6 Prep (Rules R1-R4), & 132-Gen Hard Smoke Gate."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import gzip
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from nagi_quant.eval_harness import (
    analyze_generation_health,
    extract_math_boxed,
    math_answers_equiv_v2,
)
from nagi_quant.post_rco_codecs import (
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    read_gguf_index,
    read_tensor_raw,
)
from nagi_quant.run_post_rco import (
    BF16_FILE,
    BF16_REPO,
    MuseGlimmerGGUFModel,
    _download_cached,
    _extract_mc_letter_v2,
    _find_bin,
    _grade_humaneval_one,
    _load_eval_benchmarks,
    _norm_text,
    _stop_llama_server,
    _tokenize_server,
    _wait_server,
)
from nagi_quant.run_sprint import (
    E19_DOMAIN_IDS,
    TextDedupIndex,
    _KeepAliveClient,
    _apply_template_server,
    _chat_one_full,
    _complete_tokens_one,
    _get_bos_id,
    _map_stem_subject,
)

_R4_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?![A-Za-z0-9_.])")
_R4_COMMA_LIST_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\s*,\s*-?\d+){13,}(?![A-Za-z0-9_.])")
_R12_DELIM_SET = frozenset({
    "", ",", ".", ";", ":", "(", ")", "[", "]", "{", "}", "$", "\\", "=", "+", "-", "*", "/",
    "_", "'", '"', "`", "|", "<", ">", "#", "&", "%", "^", "~", "!", "@", "\\n",
    "---", "==", "!=", "<=", ">=", "->", "=>", "**", "//",
})
_R12_DELIM_CHARS = frozenset(" ,.;:()[]{}$\\=+-*/_'\"`|<>#&%^~!@\t\n\r0123456789")
_R2_STOPWORDS = frozenset({
    "the", "of", "and", "to", "in", "is", "for", "that", "with", "as", "by", "or",
    "an", "at", "on", "be", "from", "this", "are", "not", "if", "so", "we", "it",
    "frac", "cdot", "left", "right", "text", "times", "sqrt", "sum", "quad",
    "mathbf", "mathrm", "begin", "end", "pm", "mp", "le", "ge", "neq", "approx",
    "equiv", "bmod", "pmod", "cos", "sin", "tan", "log", "ln", "exp", "int", "lim",
    "def", "return", "else", "elif", "none", "true", "false",
})


def _decode_bpe_tokens(toks: Sequence[int], tokenizer_tokens: Sequence[str]) -> List[str]:
    """Decode GPT-2/o200k byte-level BPE tokens, mapping Harmony/special control tokens to '\\n'."""
    n_vocab = len(tokenizer_tokens)
    out: List[str] = []
    for t in toks:
        ti = int(t)
        if ti >= 200000 or ti < 0 or ti >= n_vocab:
            out.append("\n")
            continue
        raw = tokenizer_tokens[ti]
        if raw.startswith("<|") and raw.endswith("|>"):
            out.append("\n")
            continue
        out.append(
            raw.replace("\u0120", " ")
            .replace("\u2581", " ")
            .replace("\u010a", "\n")
            .replace("\u0109", "\t")
        )
    return out


def _char_to_token_idx(
    char_pos: int,
    text: str,
    n_tokens: int,
    token_texts: Optional[Sequence[str]],
) -> int:
    if n_tokens <= 0:
        return 0
    if token_texts is not None and len(token_texts) == n_tokens:
        joined_len = sum(len(s) for s in token_texts)
        if joined_len > 0:
            target = char_pos if joined_len == len(text) else int(round(char_pos * joined_len / max(1, len(text))))
            cum = 0
            for idx, piece in enumerate(token_texts):
                cum += len(piece)
                if cum >= target:
                    return idx + 1
            return n_tokens
    return max(1, min(n_tokens, int(round((char_pos / max(1, len(text))) * n_tokens))))


def detect_onpolicy_repeat_onset(
    token_ids: Sequence[int],
    text: str,
    token_texts: Optional[Sequence[str]] = None,
) -> Tuple[Optional[int], str]:
    """Pre-teacher onset detector (Rules R1-R4). Returns earliest `(cut_token_idx, reason)` or `(None, '')`."""
    n_tok = len(token_ids)
    if n_tok == 0:
        return None, ""

    best_cut: Optional[int] = None
    best_reason = ""
    best_prio = 99

    def _consider(cut_idx: int, reason: str, prio: int) -> None:
        nonlocal best_cut, best_reason, best_prio
        c = max(0, min(n_tok, int(cut_idx)))
        if best_cut is None or c < best_cut or (c == best_cut and prio < best_prio):
            best_cut = c
            best_reason = reason
            best_prio = prio

    has_tt = token_texts is not None and len(token_texts) == n_tok

    # Rule R1: Short-period consecutive repeat
    # - n=1: skip whitespace/delimiters/digits unless '?' in token; >=3 for '?' else >=4 -> cut = onset + 2
    for onset in range(n_tok - 2):
        if best_cut is not None and onset + 2 >= best_cut:
            break
        tid = token_ids[onset]
        if int(tid) >= 200000:
            continue
        has_q = False
        if has_tt:
            tt = token_texts[onset]  # type: ignore[index]
            has_q = "?" in tt
            if not has_q:
                st = tt.strip()
                if st == "" or st in _R12_DELIM_SET or all(ch in _R12_DELIM_CHARS for ch in tt):
                    continue
        need = 3 if has_q else 4
        if onset + need <= n_tok and all(token_ids[onset + k] == tid for k in range(1, need)):
            _consider(onset + 2, "R1_short_repeat", 1)
            break

    # - n in (2, 3, 4): >=3 consecutive for content ('?' or >=2 alpha chars), >=6 for pure delim/numeric -> onset + 2*n
    for n in (2, 3, 4):
        limit = n_tok - 3 * n + 1
        if limit <= 0:
            continue
        for onset in range(limit):
            if best_cut is not None and onset + 2 * n >= best_cut:
                break
            pat = token_ids[onset : onset + n]
            if (
                token_ids[onset + n : onset + 2 * n] == pat
                and token_ids[onset + 2 * n : onset + 3 * n] == pat
            ):
                if has_tt:
                    nt = token_texts[onset : onset + n]  # type: ignore[index]
                    if not any(t.strip() != "" for t in nt):
                        continue
                    joined = "".join(nt)
                    has_q = "?" in joined
                    alpha_cnt = sum(1 for ch in joined if ch.isalpha())
                    if (not has_q) and alpha_cnt < 2:
                        if not (
                            onset + 6 * n <= n_tok
                            and all(token_ids[onset + k * n : onset + (k + 1) * n] == pat for k in range(3, 6))
                        ):
                            continue
                _consider(onset + 2 * n, "R1_short_repeat", 1)
                break

    # Rule R2: Windowed repetition flood in 32-token sliding window -> right after 3rd occurrence
    win_pos: Dict[int, Deque[int]] = {}
    for i, tid in enumerate(token_ids):
        if best_cut is not None and i >= best_cut + 32:
            break
        if int(tid) >= 200000:
            continue
        is_qq = False
        is_single_q = False
        if has_tt:
            tt = token_texts[i]  # type: ignore[index]
            if "??" in tt:
                is_qq = True
            elif "?" in tt:
                is_single_q = True
            else:
                st = tt.strip()
                if st in _R12_DELIM_SET or all(ch in _R12_DELIM_CHARS for ch in tt):
                    continue
                alpha_chars = [ch for ch in st if ch.isalpha()]
                if len(alpha_chars) <= 1 or len(st) <= 2:
                    continue
                if st.startswith("\\") or st.lower() in _R2_STOPWORDS:
                    continue
        dq = win_pos.get(tid)
        if dq is None:
            dq = collections.deque()
            win_pos[tid] = dq
        while dq and dq[0] <= i - 32:
            dq.popleft()
        dq.append(i)
        thresh = 8 if is_qq else (10 if is_single_q else 8)
        if len(dq) >= thresh:
            _consider(dq[2] + 1, "R2_window_flood", 2)
            break

    # Rule R3: Longer cycle without crossing Harmony <|channel|>/<|end|>/<|start|>/<|message|> control tokens
    ctrl_prefix = [0] * (n_tok + 1)
    for k in range(n_tok):
        is_c = int(token_ids[k]) >= 200000
        if (not is_c) and has_tt:
            ttk = token_texts[k]  # type: ignore[index]
            if "<|channel|>" in ttk or "<|end|>" in ttk or "<|start|>" in ttk or "<|message|>" in ttk:
                is_c = True
        ctrl_prefix[k + 1] = ctrl_prefix[k] + (1 if is_c else 0)

    # R3a: 8-gram repeating >= 6 non-overlapping times within 160 tokens (no ctrl) -> start of 3rd occ
    if n_tok >= 48:
        seen8: Dict[Tuple[int, ...], Deque[int]] = {}
        for i in range(n_tok - 8 + 1):
            if best_cut is not None and i >= best_cut:
                break
            if ctrl_prefix[i + 8] != ctrl_prefix[i]:
                continue
            if has_tt and not any(t.strip() != "" for t in token_texts[i : i + 8]):  # type: ignore[index]
                continue
            gram8 = tuple(token_ids[i : i + 8])
            dq8 = seen8.get(gram8)
            if dq8 is None:
                dq8 = collections.deque()
                seen8[gram8] = dq8
            while dq8 and (i - dq8[0]) > 160:
                dq8.popleft()
            if dq8 and (i - dq8[-1]) < 8:
                continue
            dq8.append(i)
            if len(dq8) >= 6 and ctrl_prefix[i + 8] == ctrl_prefix[dq8[0]]:
                _consider(dq8[2], "R3_long_cycle", 3)
                break

    # R3b: 16-gram repeating >= 5 non-overlapping times within 256 tokens OR >= 3 back-to-back (no ctrl)
    if n_tok >= 48:
        seen16: Dict[Tuple[int, ...], Deque[int]] = {}
        for i in range(n_tok - 16 + 1):
            if best_cut is not None and i >= best_cut:
                break
            if ctrl_prefix[i + 16] != ctrl_prefix[i]:
                continue
            if has_tt and not any(t.strip() != "" for t in token_texts[i : i + 16]):  # type: ignore[index]
                continue
            gram16 = tuple(token_ids[i : i + 16])
            dq16 = seen16.get(gram16)
            if dq16 is None:
                dq16 = collections.deque()
                seen16[gram16] = dq16
            while dq16 and (i - dq16[0]) > 256:
                dq16.popleft()
            if dq16 and (i - dq16[-1]) < 16:
                continue
            dq16.append(i)
            if len(dq16) >= 5 and ctrl_prefix[i + 16] == ctrl_prefix[dq16[0]]:
                _consider(dq16[2], "R3_long_cycle", 3)
                break
            if (
                len(dq16) >= 3
                and (dq16[-1] - dq16[-2] == 16)
                and (dq16[-2] - dq16[-3] == 16)
                and ctrl_prefix[i + 16] == ctrl_prefix[dq16[-3]]
            ):
                _consider(dq16[-1], "R3_long_cycle", 3)
                break

    # R3c: 24-gram repeating >= 3 non-overlapping times within 256 tokens OR exact back-to-back x2 (no ctrl)
    if n_tok >= 48:
        seen24: Dict[Tuple[int, ...], Deque[int]] = {}
        for i in range(n_tok - 24 + 1):
            if best_cut is not None and i >= best_cut:
                break
            if ctrl_prefix[i + 24] != ctrl_prefix[i]:
                continue
            if has_tt and not any(t.strip() != "" for t in token_texts[i : i + 24]):  # type: ignore[index]
                continue
            gram24 = tuple(token_ids[i : i + 24])
            dq24 = seen24.get(gram24)
            if dq24 is None:
                dq24 = collections.deque()
                seen24[gram24] = dq24
            while dq24 and (i - dq24[0]) > 256:
                dq24.popleft()
            if dq24 and (i - dq24[-1]) < 24:
                continue
            if dq24 and (i - dq24[-1]) == 24 and ctrl_prefix[i + 24] == ctrl_prefix[dq24[-1]]:
                _consider(i, "R3_long_cycle", 3)
                break
            dq24.append(i)
            if len(dq24) >= 3 and ctrl_prefix[i + 24] == ctrl_prefix[dq24[0]]:
                _consider(i, "R3_long_cycle", 3)
                break

    # Rule R4: Monotonic constant-step arithmetic spiral
    # - Strictly constant non-zero step (1 <= abs(d) <= 100, gap <= 24 chars) for >= 10 ints (>= 12 if |d| == 1)
    # - OR >= 14 comma-separated ints with >= 12 consecutive strictly monotonic bounded-step (1 <= |d| <= 100) values
    # Cut right after the 4th integer of the spiral run!
    if text:
        nums: List[Tuple[int, int, int]] = []
        for m in _R4_INT_RE.finditer(text):
            raw = m.group(0)
            if len(raw) <= 15:
                nums.append((m.start(), m.end(), int(raw)))
        if len(nums) >= 10:
            run_start = 0
            run_len = 1
            prev_d: Optional[int] = None
            for idx in range(1, len(nums)):
                gap = nums[idx][0] - nums[idx - 1][1]
                d = nums[idx][2] - nums[idx - 1][2]
                if gap <= 24 and d != 0 and 1 <= abs(d) <= 100 and d == prev_d:
                    run_len += 1
                    need_r4 = 12 if abs(d) == 1 else 10
                    if run_len >= need_r4:
                        cut_c = nums[run_start + 3][1]
                        _consider(_char_to_token_idx(cut_c, text, n_tok, token_texts), "R4_numeric_spiral", 4)
                        break
                elif gap <= 24 and d != 0 and 1 <= abs(d) <= 100:
                    run_start = idx - 1
                    run_len = 2
                    prev_d = d
                else:
                    run_start = idx
                    run_len = 1
                    prev_d = None

        for m_comma in _R4_COMMA_LIST_RE.finditer(text):
            inner_matches = [m for m in _R4_INT_RE.finditer(m_comma.group(0)) if len(m.group(0)) <= 15]
            if len(inner_matches) < 14:
                continue
            vals = [int(m.group(0)) for m in inner_matches]
            mono_start = 0
            mono_len = 1
            mono_dir = 0
            for j in range(1, len(vals)):
                d = vals[j] - vals[j - 1]
                cur_dir = 1 if (1 <= d <= 100) else (-1 if (-100 <= d <= -1) else 0)
                if cur_dir != 0 and cur_dir == mono_dir:
                    mono_len += 1
                    if mono_len >= 12:
                        cut_c = m_comma.start() + inner_matches[mono_start + 3].end()
                        _consider(_char_to_token_idx(cut_c, text, n_tok, token_texts), "R4_numeric_spiral", 4)
                        break
                elif cur_dir != 0:
                    mono_start = j - 1
                    mono_len = 2
                    mono_dir = cur_dir
                else:
                    mono_start = j
                    mono_len = 1
                    mono_dir = 0

    return best_cut, best_reason


def patch_gguf_output_norm_scale(src_gguf: str, dst_gguf: str, scale: float) -> Dict[str, Any]:
    """Copy `src_gguf` to `dst_gguf` and scale ONLY `output_norm.weight` by `scale` without mutating source."""
    src = Path(src_gguf)
    dst = Path(dst_gguf)
    if not src.exists():
        raise FileNotFoundError(f"Source GGUF not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("dst_gguf must be distinct from src_gguf so source is never mutated")
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f == 0.0:
        raise ValueError(f"Invalid scale: {scale}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)

    _, tidx = read_gguf_index(dst)
    if "output_norm.weight" not in tidx:
        raise KeyError(f"Tensor 'output_norm.weight' not found in {dst}")
    info = tidx["output_norm.weight"]

    with open(dst, "r+b") as f:
        raw = read_tensor_raw(f, info)
        if info.qtype_id == TYPE_F32:
            w_old = raw.view(np.float32).copy()
            old_norm = float(np.linalg.norm(w_old.astype(np.float64)))
            w_new = (w_old.astype(np.float64) * scale_f).astype(np.float32)
            new_norm = float(np.linalg.norm(w_new.astype(np.float64)))
            new_bytes = np.ascontiguousarray(w_new).view(np.uint8).tobytes()
        elif info.qtype_id == TYPE_F16:
            w_old = raw.view(np.float16).astype(np.float32)
            old_norm = float(np.linalg.norm(w_old.astype(np.float64)))
            w_new = (w_old.astype(np.float64) * scale_f).astype(np.float16)
            new_norm = float(np.linalg.norm(w_new.astype(np.float64)))
            new_bytes = np.ascontiguousarray(w_new).view(np.uint8).tobytes()
        elif info.qtype_id == TYPE_BF16:
            w_t = torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).float()
            old_norm = float(w_t.double().norm().item())
            w_new_t = (w_t.double() * scale_f).to(torch.bfloat16)
            new_norm = float(w_new_t.float().double().norm().item())
            new_bytes = w_new_t.view(torch.uint16).numpy().tobytes()
        else:
            raise ValueError(f"Unsupported output_norm.weight qtype_id={info.qtype_id}")

        if len(new_bytes) != info.n_bytes:
            raise ValueError(f"Byte length mismatch for output_norm.weight: {len(new_bytes)} != {info.n_bytes}")
        f.seek(info.data_offset)
        f.write(new_bytes)
        f.flush()
        os.fsync(f.fileno())

    src_size = src.stat().st_size
    dst_size = dst.stat().st_size
    assert src_size == dst_size, f"File size changed: src={src_size} != dst={dst_size}"
    ratio = new_norm / max(old_norm, 1e-12)
    tol = 5e-3 if info.qtype_id in (TYPE_F16, TYPE_BF16) else 1e-4
    assert abs(ratio - abs(scale_f)) <= tol * max(1.0, abs(scale_f)), (
        f"Unexpected norm ratio {ratio:.6f} vs expected |scale|={abs(scale_f):.6f}"
    )

    return {
        "src_gguf": str(src),
        "dst_gguf": str(dst),
        "scale": scale_f,
        "tensor": "output_norm.weight",
        "qtype_id": int(info.qtype_id),
        "data_offset": int(info.data_offset),
        "n_bytes": int(info.n_bytes),
        "file_bytes": int(dst_size),
        "old_norm": round(old_norm, 6),
        "new_norm": round(new_norm, 6),
        "norm_ratio": round(ratio, 6),
    }


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a, b], [c, d]]."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n <= 0:
        return 1.0
    denom = math.comb(n, c1)
    if denom <= 0:
        return 1.0

    def _p(k: int) -> float:
        return (math.comb(r1, k) * math.comb(r2, c1 - k)) / denom

    p_obs = _p(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_val = sum(_p(k) for k in range(lo, hi + 1) if _p(k) <= p_obs + 1e-12)
    return min(1.0, max(0.0, float(p_val)))


def _start_llama_server_e20(
    gguf_path: Path,
    port: int,
    ctx_size: int,
    parallel: int,
    threads_http: int = 16,
    reasoning_effort: str = "low",
    ngl: int = 99,
    llama_server_bin: str = "",
    no_mmap: bool = False,
) -> Tuple[subprocess.Popen, Path]:
    srv_bin = llama_server_bin.strip() if llama_server_bin else _find_bin("llama-server")
    log_path = Path(tempfile.gettempdir()) / f"llama_server_e20_{port}.log"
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
        t_wait0 = time.time()
        while time.time() - t_wait0 < 300.0:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"llama-server exited early with rc={rc} on port {port}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        return proc, log_path
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to start on port {port} within 300s")
    except Exception:
        _stop_llama_server(proc, log_path, dump_tail=True)
        raise


def _format_bench_prompt(task: str, row: Dict[str, Any]) -> str:
    letters = "ABCDEFGHIJ"
    if task == "math":
        return f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{row['problem']}"
    if task == "mmlu":
        opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(row["options"][:10]))
        return f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{row['question']}\n\n{opts}"
    if task == "he":
        return f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
    return str(row.get("prompt", ""))


def _build_canary_stress_jobs(benches: Dict[str, Any]) -> List[Tuple[str, int, int, str]]:
    """Build exact 32-gen canary stress prompt set: he 145x12, he 39x12, mmlu {66,140,151,170}x2."""
    jobs: List[Tuple[str, int, int, str]] = []
    for idx in (145, 39):
        p = _format_bench_prompt("he", benches["humaneval"][idx])
        for sid in range(12):
            jobs.append(("he", idx, sid, p))
    for idx in (66, 140, 151, 170):
        p = _format_bench_prompt("mmlu", benches["mmlu_pro_stem"][idx])
        for sid in range(2):
            jobs.append(("mmlu", idx, sid, p))
    return jobs


def _run_chat_and_health_batch(
    port: int,
    jobs: Sequence[Tuple[str, int, int, str]],
    *,
    arm_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed_base: int,
    parallel: int,
    deadline_ts: Optional[float] = None,
    stop_flag: Optional[List[bool]] = None,
) -> List[Dict[str, Any]]:
    def _one(pos_item: Tuple[int, Tuple[str, int, int, str]]) -> Tuple[int, Dict[str, Any]]:
        pos, (task, idx, sid, prompt) = pos_item
        req_seed = seed_base + (0 if task == "he" else (100000 if task == "mmlu" else 200000)) + idx * 1009 + sid
        c, r, pt, ct = _chat_one_full(
            port, prompt, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k, seed=req_seed,
        )
        full_txt = f"{r}\n{c}".strip() if r else c
        return pos, {
            "arm": arm_name,
            "task": task,
            "idx": idx,
            "sample_id": sid,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "max_tokens": max_tokens,
            "reasoning_content": r,
            "content": c,
            "_full_text": full_txt,
        }

    if not jobs:
        return []
    workers = max(1, min(int(parallel), len(jobs)))
    results_by_pos: Dict[int, Dict[str, Any]] = {}
    aborted = False
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        active = {ex.submit(_one, (pos, item)) for pos, item in enumerate(jobs)}
        while active:
            if (stop_flag is not None and stop_flag[0]) or (deadline_ts is not None and time.time() >= deadline_ts):
                aborted = True
                for rf in active:
                    rf.cancel()
                break
            done_f, active = concurrent.futures.wait(
                active, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done_f:
                try:
                    pos, rec = fut.result()
                    results_by_pos[pos] = rec
                except Exception:
                    if (stop_flag is not None and stop_flag[0]) or (deadline_ts is not None and time.time() >= deadline_ts):
                        aborted = True
                        continue
                    raise
    finally:
        ex.shutdown(wait=(not aborted), cancel_futures=True)

    recs = [results_by_pos[pos] for pos in sorted(results_by_pos)]
    if not recs:
        return []

    tok_seqs: List[Optional[List[int]]] = [None] * len(recs)
    if not (stop_flag is not None and stop_flag[0]):
        tok_ex = concurrent.futures.ThreadPoolExecutor(max_workers=16)
        tok_aborted = False
        try:
            tok_futs = {
                tok_ex.submit(_tokenize_server, port, rec["_full_text"], False): idx
                for idx, rec in enumerate(recs)
            }
            active_t = set(tok_futs.keys())
            while active_t:
                if (stop_flag is not None and stop_flag[0]) or (deadline_ts is not None and time.time() >= deadline_ts + 20.0):
                    tok_aborted = True
                    for rf in active_t:
                        rf.cancel()
                    break
                done_t, active_t = concurrent.futures.wait(
                    active_t, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for tf in done_t:
                    try:
                        tok_seqs[tok_futs[tf]] = tf.result()
                    except Exception:
                        tok_aborted = True
        finally:
            tok_ex.shutdown(wait=(not tok_aborted), cancel_futures=True)

    for rec, tids in zip(recs, tok_seqs):
        h = analyze_generation_health(
            rec["_full_text"],
            token_ids=tids,
            completion_tokens=rec["completion_tokens"],
            max_tokens=max_tokens,
        )
        rec["is_loop"] = bool(h["is_loop"])
        rec["loop_reason"] = str(h["loop_reason"])
        rec["is_truncated"] = bool(h["is_truncated"])
        rec["channels"] = h["channels"]
        del rec["_full_text"]
    return recs


def _summarize_arm_recs(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    n_loops = sum(1 for r in recs if r["is_loop"])
    n_truncs = sum(1 for r in recs if r["is_truncated"])
    cts = [int(r["completion_tokens"]) for r in recs]
    by_item: Dict[str, Dict[str, Any]] = {}
    reason_counts = {"16gram": 0, "motif": 0, "arithmetic_spiral": 0}
    for r in recs:
        key = f"{r['task']}_{r['idx']}"
        ent = by_item.setdefault(key, {"n": 0, "loops": 0, "truncs": 0, "reasons": {}})
        ent["n"] += 1
        if r["is_loop"]:
            ent["loops"] += 1
            rs = r["loop_reason"]
            if rs in reason_counts:
                reason_counts[rs] += 1
            ent["reasons"][rs] = ent["reasons"].get(rs, 0) + 1
        if r["is_truncated"]:
            ent["truncs"] += 1
    return {
        "n": n,
        "n_loops": n_loops,
        "n_truncs": n_truncs,
        "loop_reasons": reason_counts,
        "by_item": by_item,
        "mean_tokens": round(float(np.mean(cts)), 2) if cts else 0.0,
        "p90_tokens": round(float(np.percentile(cts, 90)), 1) if cts else 0.0,
        "max_tokens_seen": int(max(cts)) if cts else 0,
    }


def _choose_canary_branch(
    arm_a: Dict[str, Any],
    arm_b: Dict[str, Any],
    arm_c: Dict[str, Any],
    step0b: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    a_bad = int(arm_a["n_loops"]) + int(arm_a["n_truncs"])
    b_loops = int(arm_b["n_loops"])
    c_loops = int(arm_c["n_loops"])
    norm_helped = c_loops < b_loops

    if a_bad == 0:
        if step0b is None:
            return (
                "reuse_s1a",
                f"Arm A (S1a) had 0 loops / 0 truncs on stress-32 (Arm B={b_loops}, Arm C={c_loops}); reuse S1a directly for Stage 3.",
            )
        sb_bad = int(step0b["n_loops"]) + int(step0b["n_truncs"])
        he_pct = float(step0b["he164_pct"])
        if sb_bad == 0 and he_pct >= 86.0:
            return (
                "reuse_s1a",
                f"Arm A (S1a) passed stress-32 (0/0) AND Step 0b (0/0, HE-164={he_pct:.2f}%, he116={step0b['he116_ok']}/8); reuse S1a for Stage 3.",
            )
        if sb_bad <= 2 and he_pct >= 82.0:
            return (
                "rebuild_s2_zeronope",
                f"Arm A passed stress-32 but Step 0b had loops={step0b['n_loops']} truncs={step0b['n_truncs']} HE={he_pct:.2f}%; rebuild Stage 2 with zero-NoPE protection.",
            )
        return (
            "rebuild_a1_minimal",
            f"Arm A degraded in Step 0b (loops={step0b['n_loops']} truncs={step0b['n_truncs']} HE={he_pct:.2f}%); rebuild with minimal A1 Stage 2 plan.",
        )

    if int(arm_a["n_loops"]) <= 3 and int(arm_a["n_truncs"]) <= 3:
        return (
            "rebuild_s2_zeronope",
            f"Arm A (S1a) showed moderate stress instability (loops={arm_a['n_loops']}, truncs={arm_a['n_truncs']}, norm1015_helped={norm_helped}); rebuild Stage 2 with zero-NoPE protection.",
        )
    return (
        "rebuild_a1_minimal",
        f"Arm A (S1a) showed severe stress instability (loops={arm_a['n_loops']}, truncs={arm_a['n_truncs']}, norm1015_helped={norm_helped}); fall back to minimal A1 Stage 2 plan.",
    )


def cmd_e20_canary(args: argparse.Namespace) -> None:
    """Step 0 Causal Canary (3 arms x 32 stress gens + conditional Step 0b HE-164+he116x8 on warm Arm A server)."""
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)

    s1a_gguf = Path(args.s1a_gguf)
    e19_gguf = Path(args.e19_gguf)
    norm_scale = float(getattr(args, "norm_scale", 1.015))
    max_tokens = int(getattr(args, "max_tokens", 2560))
    ctx_size = int(getattr(args, "ctx_size", 3584))
    parallel = int(getattr(args, "parallel", 32))
    temperature = float(getattr(args, "temperature", 0.6))
    top_p = float(getattr(args, "top_p", 0.95))
    top_k = int(getattr(args, "top_k", 40))
    seed_base = int(getattr(args, "seed_base", 202620))
    port = int(getattr(args, "port", 18960))
    skip_step0b = bool(getattr(args, "skip_step0b", False))
    work_s = int(getattr(args, "work_s", 720))
    deadline_ts = t0 + max(60, work_s - 30)

    benches = _load_eval_benchmarks(cache_dir)
    stress_jobs = _build_canary_stress_jobs(benches)
    assert len(stress_jobs) == 32, f"Expected 32 stress jobs, got {len(stress_jobs)}"

    stop_flag: List[bool] = [False]
    prev_sigterm: Any = None
    registered_sigterm = False
    if threading.current_thread() is threading.main_thread():
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            stop_flag[0] = True

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        registered_sigterm = True

    def _write_arm_ckpt(name: str, payload: Dict[str, Any]) -> None:
        p_arm = out_dir / f"canary_arm_{name}.json"
        p_tmp = p_arm.with_suffix(".json.tmp")
        p_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(p_tmp, p_arm)

    all_recs: List[Dict[str, Any]] = []
    arm_a_sum: Optional[Dict[str, Any]] = None
    arm_b_sum: Optional[Dict[str, Any]] = None
    arm_c_sum: Optional[Dict[str, Any]] = None
    step0b_summary: Optional[Dict[str, Any]] = None
    patch_meta: Dict[str, Any] = {}
    tmp_norm_path = Path(tempfile.gettempdir()) / f"e19_norm{int(round(norm_scale * 1000))}.gguf"
    if tmp_norm_path.exists():
        tmp_norm_path = Path(tempfile.gettempdir()) / f"e19_norm{int(round(norm_scale * 1000))}_{os.getpid()}.gguf"
    summary_written = False

    def _write_canary_outputs(*, partial: bool = False) -> Dict[str, Any]:
        nonlocal summary_written
        resp_gz = out_dir / "canary_responses.jsonl.gz"
        with gzip.open(resp_gz, "wt", encoding="utf-8") as gf:
            for r in all_recs:
                gf.write(json.dumps(r, ensure_ascii=False) + "\n")

        p_ab = (
            fisher_exact_two_sided(
                arm_a_sum["n_loops"], arm_a_sum["n"] - arm_a_sum["n_loops"],
                arm_b_sum["n_loops"], arm_b_sum["n"] - arm_b_sum["n_loops"],
            )
            if (arm_a_sum is not None and arm_b_sum is not None)
            else None
        )
        p_bc = (
            fisher_exact_two_sided(
                arm_b_sum["n_loops"], arm_b_sum["n"] - arm_b_sum["n_loops"],
                arm_c_sum["n_loops"], arm_c_sum["n"] - arm_c_sum["n_loops"],
            )
            if (arm_b_sum is not None and arm_c_sum is not None)
            else None
        )
        if arm_a_sum is not None and arm_b_sum is not None and arm_c_sum is not None:
            rec_branch, rec_rationale = _choose_canary_branch(arm_a_sum, arm_b_sum, arm_c_sum, step0b_summary)
        else:
            rec_branch, rec_rationale = "incomplete", "Canary aborted before all 3 arms completed."

        summary = {
            "stage": "e20_canary",
            "partial": bool(partial or stop_flag[0]),
            "s1a_gguf": str(s1a_gguf),
            "e19_gguf": str(e19_gguf),
            "norm_scale": norm_scale,
            "norm_patch": patch_meta,
            "sampling": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": max_tokens,
                "ctx_size": ctx_size,
                "parallel": parallel,
                "seed_base": seed_base,
            },
            "arms": {
                "s1a": arm_a_sum,
                "e19_final": arm_b_sum,
                "e19_final_norm1015": arm_c_sum,
            },
            "step0b": step0b_summary,
            "fisher_exact_p": {
                "arm_a_vs_arm_b": round(p_ab, 6) if p_ab is not None else None,
                "arm_b_vs_arm_c": round(p_bc, 6) if p_bc is not None else None,
            },
            "recommended_stage2_branch": rec_branch,
            "recommendation_rationale": rec_rationale,
            "responses_path": str(resp_gz),
            "wall_s": round(time.time() - t0, 2),
        }
        p_sum = out_dir / "canary_summary.json"
        p_tmp = p_sum.with_suffix(".json.tmp")
        p_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(p_tmp, p_sum)
        summary_written = True
        return summary

    try:
        # --- Arm A: S1a (+ conditional Step 0b on the SAME warm server!) ---
        t_a = time.time()
        print(f"[e20-canary] Arm A (s1a): {s1a_gguf.name} ({len(stress_jobs)} stress gens, max_tok={max_tokens})...", flush=True)
        srv_a, log_a = _start_llama_server_e20(
            s1a_gguf, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16,
            reasoning_effort="low", ngl=99,
        )
        step0b_recs: List[Dict[str, Any]] = []
        t_0b_gen = 0.0
        try:
            recs_a = _run_chat_and_health_batch(
                port, stress_jobs, arm_name="s1a", max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k, seed_base=seed_base,
                parallel=parallel, deadline_ts=deadline_ts, stop_flag=stop_flag,
            )
            all_recs.extend(recs_a)
            arm_a_sum = _summarize_arm_recs(recs_a)
            arm_a_sum["wall_s"] = round(time.time() - t_a, 2)
            _write_arm_ckpt("s1a", arm_a_sum)
            print(
                f"[e20-canary] Arm A done in {arm_a_sum['wall_s']}s | loops={arm_a_sum['n_loops']} "
                f"truncs={arm_a_sum['n_truncs']} reasons={arm_a_sum['loop_reasons']}",
                flush=True,
            )

            # Conditional Step 0b on SAME warm server ONLY if Arm A has 0 loops & 0 truncs
            # AND >= 340s remains before deadline (reserving >= 220s for Arms B & C!)
            rem_s = deadline_ts - time.time()
            if (
                (not skip_step0b)
                and (not stop_flag[0])
                and arm_a_sum["n"] == len(stress_jobs)
                and arm_a_sum["n_loops"] == 0
                and arm_a_sum["n_truncs"] == 0
                and rem_s >= 340.0
            ):
                t_0b = time.time()
                jobs_0b: List[Tuple[str, int, int, str]] = [
                    ("he", idx, 0, _format_bench_prompt("he", row))
                    for idx, row in enumerate(benches["humaneval"])
                ]
                p_116 = _format_bench_prompt("he", benches["humaneval"][116])
                for sid in range(1, 9):
                    jobs_0b.append(("he", 116, sid, p_116))
                assert len(jobs_0b) == 172
                step0b_deadline = deadline_ts - 220.0
                print(
                    f"[e20-canary] Step 0b triggered on warm Arm A server ({len(jobs_0b)} gens: "
                    f"HE-164 + he 116 x 8, budget={step0b_deadline - t_0b:.0f}s)...",
                    flush=True,
                )
                step0b_recs = _run_chat_and_health_batch(
                    port, jobs_0b, arm_name="s1a_step0b", max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k, seed_base=seed_base + 50000,
                    parallel=parallel, deadline_ts=step0b_deadline, stop_flag=stop_flag,
                )
                all_recs.extend(step0b_recs)
                t_0b_gen = round(time.time() - t_0b, 2)
            elif (not skip_step0b) and arm_a_sum["n_loops"] == 0 and arm_a_sum["n_truncs"] == 0 and rem_s < 340.0:
                print(
                    f"[e20-canary] Skipping Step 0b: only {rem_s:.1f}s remaining (< 340s); reserving budget for Arms B & C.",
                    flush=True,
                )
        except Exception:
            _stop_llama_server(srv_a, log_a, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv_a, log_a, dump_tail=False)

        if step0b_recs:
            he_grade_args = [
                (
                    benches["humaneval"][r["idx"]]["prompt"],
                    r["content"],
                    benches["humaneval"][r["idx"]]["test"],
                    benches["humaneval"][r["idx"]]["entry_point"],
                )
                for r in step0b_recs
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                he_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), he_grade_args))
            for rec, ok in zip(step0b_recs, he_flags):
                rec["passed_he"] = bool(ok)
            he164_flags = [ok for rec, ok in zip(step0b_recs, he_flags) if rec["sample_id"] == 0]
            he116_flags = [ok for rec, ok in zip(step0b_recs, he_flags) if rec["idx"] == 116 and rec["sample_id"] > 0]
            sb_sum = _summarize_arm_recs(step0b_recs)
            step0b_summary = {
                **sb_sum,
                "he164_ok": sum(1 for x in he164_flags if x),
                "he164_n": len(he164_flags),
                "he164_pct": round(100.0 * sum(1 for x in he164_flags if x) / max(1, len(he164_flags)), 2),
                "he116_ok": sum(1 for x in he116_flags if x),
                "he116_n": len(he116_flags),
                "gen_wall_s": t_0b_gen,
                "complete": len(step0b_recs) == 172,
            }
            _write_arm_ckpt("step0b", step0b_summary)
            print(
                f"[e20-canary] Step 0b graded | HE-164={step0b_summary['he164_ok']}/{step0b_summary['he164_n']} "
                f"({step0b_summary['he164_pct']}%) he116={step0b_summary['he116_ok']}/{step0b_summary['he116_n']} "
                f"loops={step0b_summary['n_loops']} truncs={step0b_summary['n_truncs']}",
                flush=True,
            )

        if stop_flag[0]:
            print("[e20-canary] SIGTERM received after Arm A; writing partial summary.", flush=True)
            _write_canary_outputs(partial=True)
            return

        # --- Arm B: E19 final ---
        t_b = time.time()
        print(f"[e20-canary] Arm B (e19_final): {e19_gguf.name} ({len(stress_jobs)} stress gens)...", flush=True)
        srv_b, log_b = _start_llama_server_e20(
            e19_gguf, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16,
            reasoning_effort="low", ngl=99,
        )
        try:
            recs_b = _run_chat_and_health_batch(
                port, stress_jobs, arm_name="e19_final", max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k, seed_base=seed_base,
                parallel=parallel, deadline_ts=deadline_ts, stop_flag=stop_flag,
            )
            all_recs.extend(recs_b)
            arm_b_sum = _summarize_arm_recs(recs_b)
            arm_b_sum["wall_s"] = round(time.time() - t_b, 2)
            _write_arm_ckpt("e19_final", arm_b_sum)
        except Exception:
            _stop_llama_server(srv_b, log_b, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv_b, log_b, dump_tail=False)
        print(
            f"[e20-canary] Arm B done in {arm_b_sum['wall_s']}s | loops={arm_b_sum['n_loops']} "
            f"truncs={arm_b_sum['n_truncs']} reasons={arm_b_sum['loop_reasons']}",
            flush=True,
        )

        if stop_flag[0]:
            print("[e20-canary] SIGTERM received after Arm B; writing partial summary.", flush=True)
            _write_canary_outputs(partial=True)
            return

        # --- Arm C: E19 final with output_norm.weight *= norm_scale in /tmp (always deleted in finally!) ---
        t_c = time.time()
        tmp_dir = tmp_norm_path.parent
        need_bytes = e19_gguf.stat().st_size + 2 * (1024**3)
        free_bytes = shutil.disk_usage(tmp_dir).free
        if free_bytes < need_bytes:
            raise RuntimeError(
                f"Insufficient free space in {tmp_dir} for Arm C norm patch: "
                f"free={free_bytes / (1024**3):.2f} GiB < need={need_bytes / (1024**3):.2f} GiB"
            )
        patch_meta = patch_gguf_output_norm_scale(str(e19_gguf), str(tmp_norm_path), scale=norm_scale)
        print(
            f"[e20-canary] Arm C (e19_final_norm1015): patched output_norm ratio={patch_meta['norm_ratio']} -> {tmp_norm_path}",
            flush=True,
        )
        srv_c, log_c = _start_llama_server_e20(
            tmp_norm_path, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16,
            reasoning_effort="low", ngl=99,
        )
        try:
            recs_c = _run_chat_and_health_batch(
                port, stress_jobs, arm_name="e19_final_norm1015", max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k, seed_base=seed_base,
                parallel=parallel, deadline_ts=deadline_ts, stop_flag=stop_flag,
            )
            all_recs.extend(recs_c)
            arm_c_sum = _summarize_arm_recs(recs_c)
            arm_c_sum["wall_s"] = round(time.time() - t_c, 2)
            _write_arm_ckpt("e19_final_norm1015", arm_c_sum)
        except Exception:
            _stop_llama_server(srv_c, log_c, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv_c, log_c, dump_tail=False)
        print(
            f"[e20-canary] Arm C done in {arm_c_sum['wall_s']}s | loops={arm_c_sum['n_loops']} "
            f"truncs={arm_c_sum['n_truncs']} reasons={arm_c_sum['loop_reasons']}",
            flush=True,
        )

        summary = _write_canary_outputs(partial=stop_flag[0])
        p_ab = summary["fisher_exact_p"]["arm_a_vs_arm_b"]
        p_bc = summary["fisher_exact_p"]["arm_b_vs_arm_c"]
        print(
            f"[e20-canary] COMPLETE in {summary['wall_s']}s | A={arm_a_sum['n_loops']}/32 B={arm_b_sum['n_loops']}/32 "
            f"C={arm_c_sum['n_loops']}/32 | p(A vs B)={p_ab} p(B vs C)={p_bc} | "
            f"RECOMMEND={summary['recommended_stage2_branch']}",
            flush=True,
        )
    finally:
        tmp_norm_path.unlink(missing_ok=True)
        if not summary_written:
            try:
                _write_canary_outputs(partial=True)
            except Exception:
                pass
        if registered_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)


def _load_all_eval_forbidden_texts(cache_dir: Path) -> List[str]:
    from datasets import load_dataset

    benches = _load_eval_benchmarks(cache_dir)
    mmlu_all_p = cache_dir / "benchmarks" / "mmlu_pro_all_test_questions.json"
    if mmlu_all_p.exists():
        mmlu_all_qs: List[str] = json.loads(mmlu_all_p.read_text(encoding="utf-8"))
    else:
        ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        mmlu_all_qs = [str(r["question"]) for r in ds_mp if r.get("question")]
        mmlu_all_p.parent.mkdir(parents=True, exist_ok=True)
        mmlu_all_p.write_text(json.dumps(mmlu_all_qs), encoding="utf-8")

    out: List[str] = []
    out.extend(str(r["problem"]) for r in benches["math500"])
    out.extend(mmlu_all_qs)
    out.extend(str(r["prompt"]) for r in benches["humaneval"])
    out.extend(str(r["prompt"]) for r in benches["json200"])
    out.extend(str(r["question"]) for r in benches["gsm8k"])
    return out


_BOILERPLATE_PREFIXES = (
    "Solve the following math problem step by step and put your final answer in \\boxed{}.\n\n",
    "Solve the following math problem step by step and put your final answer in \\boxed{}.",
    "Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n",
    "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n",
)


def _strip_prompt_boilerplate(txt: str) -> str:
    s = str(txt or "")
    for bp in _BOILERPLATE_PREFIXES:
        s = s.replace(bp, " ")
    return s.strip()


def _source_onpolicy_prompts(
    prep_dir: Path,
    cpu_dir: Optional[Path],
    forbidden_idx: TextDedupIndex,
    raw_quotas: Dict[str, int],
) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Source zero-leak Harmony prompts for on-policy rollouts (reusing prep_v3_cpu if present, else streaming HF)."""
    pools: Dict[str, List[str]] = {k: [] for k in ("harmony_code", "harmony_math", "harmony_sci_chat")}
    src_counts: Dict[str, int] = {}
    seen_norm: set[str] = set()

    def _add(dom: str, txt: str) -> bool:
        if len(pools[dom]) >= raw_quotas[dom]:
            return False
        body = _strip_prompt_boilerplate(txt)
        nt = _norm_text(body)
        if not nt or nt in seen_norm or forbidden_idx.is_contaminated(body):
            return False
        seen_norm.add(nt)
        pools[dom].append(txt)
        return True

    # 1. Reuse curated zero-leak train_harmony_prompts from prep_v3_cpu.json if available
    cand_cpu_paths = []
    if cpu_dir is not None:
        cand_cpu_paths.append(cpu_dir / "prep_v3_cpu.json")
    cand_cpu_paths.extend([
        prep_dir / "prep_v3_cpu.json",
        prep_dir.parent / "e19_prep_v3_cpu_v2" / "prep_v3_cpu.json",
        prep_dir.parent / "e19_prep_v3_cpu" / "prep_v3_cpu.json",
    ])
    for cp in cand_cpu_paths:
        if cp.exists():
            data = json.loads(cp.read_text(encoding="utf-8"))
            thp = data.get("train_harmony_prompts") or {}
            reused = 0
            for dom in ("harmony_code", "harmony_math", "harmony_sci_chat"):
                lst = list(thp.get(dom, []))
                # Take from tail reversed first so we sample diverse prompts beyond initial prep_v3_gpu slice
                for p in reversed(lst):
                    if _add(dom, str(p)):
                        reused += 1
                    if len(pools[dom]) >= raw_quotas[dom]:
                        break
            src_counts["reused_prep_v3_cpu"] = reused
            break

    # 2. Top up any domain still below quota from the exact zero-leak HF sources (skipping prep_v3_cpu initial rows)
    if any(len(pools[d]) < raw_quotas[d] for d in pools):
        from datasets import load_dataset

        math_wrap = "Solve the following math problem step by step and put your final answer in \\boxed{}.\n\n"
        if len(pools["harmony_code"]) < raw_quotas["harmony_code"]:
            for repo, field, skip_n in (
                ("m-a-p/CodeFeedback-Filtered-Instruction", "query", 10_000),
                ("ise-uiuc/Magicoder-OSS-Instruct-75K", "problem", 10_000),
            ):
                if len(pools["harmony_code"]) >= raw_quotas["harmony_code"]:
                    break
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    kept = 0
                    for i_r, r in enumerate(ds):
                        if i_r < skip_n:
                            continue
                        if i_r >= skip_n + 8000:
                            break
                        q = str(r.get(field) or r.get("instruction") or "").strip()
                        if 35 <= len(q) <= 1600 and _add("harmony_code", q):
                            kept += 1
                        if len(pools["harmony_code"]) >= raw_quotas["harmony_code"]:
                            break
                    src_counts[repo] = kept
                except Exception as exc:
                    print(f"[e20-onpolicy-prep] WARNING {repo} failed: {exc}", flush=True)

        if len(pools["harmony_math"]) < raw_quotas["harmony_math"]:
            try:
                ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
                kept = 0
                for i_r, r in enumerate(ds):
                    if i_r < 14_000:
                        continue
                    if i_r >= 24_000:
                        break
                    src = str(r.get("source") or "").lower()
                    if any(bad in src for bad in ("math_500", "test", "eval")):
                        continue
                    prob = str(r.get("problem") or "").strip()
                    if 25 <= len(prob) <= 1800 and _add("harmony_math", math_wrap + prob):
                        kept += 1
                    if len(pools["harmony_math"]) >= raw_quotas["harmony_math"]:
                        break
                src_counts["AI-MO/NuminaMath-CoT"] = kept
            except Exception as exc:
                print(f"[e20-onpolicy-prep] WARNING NuminaMath failed: {exc}", flush=True)

        if len(pools["harmony_sci_chat"]) < raw_quotas["harmony_sci_chat"]:
            try:
                ds = load_dataset("MegaScience/MegaScience", split="train", streaming=True)
                kept = 0
                for i_r, r in enumerate(ds):
                    if i_r < 80_000:
                        continue
                    if i_r >= 110_000:
                        break
                    src = str(r.get("source") or "").strip().lower()
                    if src != "textbook_reasoning" or any(bad in src for bad in ("exam", "mmlu", "test", "bench")):
                        continue
                    if _map_stem_subject(str(r.get("subject") or r.get("category") or "")) is None:
                        continue
                    q = str(r.get("question") or "").strip()
                    if 25 <= len(q) <= 1600 and _add("harmony_sci_chat", q):
                        kept += 1
                    if len(pools["harmony_sci_chat"]) >= raw_quotas["harmony_sci_chat"]:
                        break
                src_counts["MegaScience"] = kept
            except Exception as exc:
                print(f"[e20-onpolicy-prep] WARNING MegaScience failed: {exc}", flush=True)

        if len(pools["harmony_sci_chat"]) < raw_quotas["harmony_sci_chat"]:
            try:
                ds = load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split="stem", streaming=True)
                kept = 0
                for i_r, r in enumerate(ds):
                    if i_r < 6000:
                        continue
                    if i_r >= 14_000:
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
                    if 20 <= len(u_txt) <= 1600 and _add("harmony_sci_chat", u_txt):
                        kept += 1
                    if len(pools["harmony_sci_chat"]) >= raw_quotas["harmony_sci_chat"]:
                        break
                src_counts["Nemotron-stem"] = kept
            except Exception as exc:
                print(f"[e20-onpolicy-prep] WARNING Nemotron-stem failed: {exc}", flush=True)

    return pools, src_counts


def select_onpolicy_pool(
    candidates: Sequence[Dict[str, Any]],
    domain_targets: Dict[str, int],
    max_trunc_frac: float = 0.20,
) -> List[Dict[str, Any]]:
    """Select target pool enforcing natural-first priority and strict realized `n_trunc / n_final <= max_trunc_frac`."""
    target_total = sum(int(v) for v in domain_targets.values())

    by_dom_nat: Dict[str, List[Dict[str, Any]]] = {d: [] for d in domain_targets}
    by_dom_tr: Dict[str, List[Dict[str, Any]]] = {d: [] for d in domain_targets}
    for c in candidates:
        d = str(c["domain"])
        if d not in domain_targets:
            continue
        if c.get("was_truncated_onset"):
            by_dom_tr[d].append(c)
        else:
            by_dom_nat[d].append(c)

    n_nat_avail = min(target_total, sum(len(by_dom_nat[d]) for d in domain_targets))
    max_trunc_allowed = min(
        int(target_total * max_trunc_frac),
        int(n_nat_avail * max_trunc_frac / max(1e-6, 1.0 - max_trunc_frac)),
    )

    picked: List[Dict[str, Any]] = []
    used_nat: Dict[str, int] = {d: 0 for d in domain_targets}
    used_tr: Dict[str, int] = {d: 0 for d in domain_targets}
    trunc_used = 0

    # Pass 1: natural rollouts per domain up to quota
    for d, q in domain_targets.items():
        take = by_dom_nat[d][:q]
        picked.extend(take)
        used_nat[d] = len(take)

    # Pass 2: fill per-domain shortfall using truncated-onset rollouts up to strict realized cap
    for d, q in domain_targets.items():
        need = q - used_nat[d]
        if need <= 0 or trunc_used >= max_trunc_allowed:
            continue
        allow = min(need, max_trunc_allowed - trunc_used)
        take = by_dom_tr[d][:allow]
        picked.extend(take)
        used_tr[d] = len(take)
        trunc_used += len(take)

    # Pass 3: if still below target_total, top up from surplus natural rollouts across other domains
    shortfall = target_total - len(picked)
    if shortfall > 0:
        for d in domain_targets:
            rem_nat = by_dom_nat[d][used_nat[d] :]
            if not rem_nat:
                continue
            take = rem_nat[:shortfall]
            picked.extend(take)
            used_nat[d] += len(take)
            shortfall -= len(take)
            if shortfall <= 0:
                break

    # Pass 4: if still short and trunc budget remains, top up from surplus truncated rollouts
    if shortfall > 0 and trunc_used < max_trunc_allowed:
        for d in domain_targets:
            rem_tr = by_dom_tr[d][used_tr[d] :]
            if not rem_tr:
                continue
            allow = min(shortfall, max_trunc_allowed - trunc_used)
            take = rem_tr[:allow]
            picked.extend(take)
            used_tr[d] += len(take)
            trunc_used += len(take)
            shortfall -= len(take)
            if shortfall <= 0 or trunc_used >= max_trunc_allowed:
                break

    # Strict realized cap invariant: trim trailing truncated items if n_trunc / n_final > max_trunc_frac
    n_nat_final = sum(1 for c in picked if not c.get("was_truncated_onset"))
    max_tr_realized = int(n_nat_final * max_trunc_frac / max(1e-6, 1.0 - max_trunc_frac))
    while sum(1 for c in picked if c.get("was_truncated_onset")) > max_tr_realized:
        for idx in range(len(picked) - 1, -1, -1):
            if picked[idx].get("was_truncated_onset"):
                picked.pop(idx)
                break

    return picked


def cmd_e20_onpolicy_prep(args: argparse.Namespace) -> None:
    """Generate T=0.6 student on-policy rollouts, apply R1-R4 truncation + 12-gram zero-leak filter,
    extract BF16 teacher Top-128+Tail+top10_logits targets, and save `onpolicy_targets.pt` + `onpolicy_meta.json`.
    """
    from nagi_quant.run_apex import _read_gguf_tokenizer_tokens, filter_leaked_train_seqs

    t0 = time.time()
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    cpu_dir = Path(args.cpu_dir) if getattr(args, "cpu_dir", "") else None
    cache_dir = Path(args.cache)
    student_gguf = Path(args.student_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_seqs = int(getattr(args, "target_seqs", 384))
    raw_prompts = int(getattr(args, "raw_prompts", 520))
    seq_len = int(getattr(args, "seq_len", 1024))
    n_predict = int(getattr(args, "n_predict", 1024))
    parallel = int(getattr(args, "parallel", 64))
    temperature = float(getattr(args, "temperature", 0.6))
    top_p = float(getattr(args, "top_p", 0.95))
    top_k = int(getattr(args, "top_k", 40))
    max_trunc_frac = float(getattr(args, "max_trunc_frac", 0.20))
    min_gen_tokens = int(getattr(args, "min_gen_tokens", 128))
    port = int(getattr(args, "port", 18962))
    work_s = int(getattr(args, "work_s", 600))
    deadline_ts = t0 + max(120, work_s - 45)

    bf16_arg = str(getattr(args, "bf16_gguf", "") or "").strip()
    bf16_path = Path(bf16_arg) if bf16_arg else _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    tokenizer_tokens = _read_gguf_tokenizer_tokens(bf16_path)
    assert tokenizer_tokens is not None and len(tokenizer_tokens) > 0, (
        f"Failed to read GGUF tokenizer tokens from {bf16_path}"
    )

    # 1. Build zero-leak forbidden index over ALL 14,215 eval items + val_128 + val_64!
    eval_forbidden_texts = _load_all_eval_forbidden_texts(cache_dir)
    val_ref_seqs: List[List[int]] = []
    val128_n = 0
    val64_n = 0
    val_decoded_texts: List[str] = []
    val128_pt = prep_dir / "teacher_val_128.pt"
    if val128_pt.exists():
        vb = torch.load(val128_pt, map_location="cpu", weights_only=True)
        v128_seqs = vb["val"]["input_ids"].tolist()
        val128_n = len(v128_seqs)
        val_ref_seqs.extend(v128_seqs)
        for seq in v128_seqs:
            val_decoded_texts.append("".join(_decode_bpe_tokens(seq, tokenizer_tokens)))

    val64_dir_arg = str(getattr(args, "val64_dir", "") or "").strip()
    val64_cands: List[Path] = []
    if val64_dir_arg:
        val64_cands.extend([Path(val64_dir_arg) / "teacher_val_jinja_64.pt", Path(val64_dir_arg) / "teacher_val_64.pt"])
    val64_cands.extend([
        prep_dir / "teacher_val_jinja_64.pt",
        prep_dir / "teacher_val_64.pt",
        prep_dir.parent / "sprint_jinja_prep_v2" / "teacher_val_jinja_64.pt",
        prep_dir.parent / "teacher_val_jinja_64.pt",
        prep_dir.parent / "teacher_val_64.pt",
    ])
    for v64_pt in val64_cands:
        if v64_pt.exists():
            vb64 = torch.load(v64_pt, map_location="cpu", weights_only=True)
            v64_seqs = vb64["val"]["input_ids"].tolist()
            val64_n = len(v64_seqs)
            val_ref_seqs.extend(v64_seqs)
            for seq in v64_seqs:
                val_decoded_texts.append("".join(_decode_bpe_tokens(seq, tokenizer_tokens)))
            break

    forbidden_idx = TextDedupIndex(
        [_strip_prompt_boilerplate(t) for t in eval_forbidden_texts]
        + [_strip_prompt_boilerplate(t) for t in val_decoded_texts],
        min_match_chars=48,
    )
    print(
        f"[e20-onpolicy-prep] Forbidden index: eval_items={len(eval_forbidden_texts)}, "
        f"val128={val128_n}, val64={val64_n}, anchors={len(forbidden_idx.anchors)}",
        flush=True,
    )

    # Exact domain targets: 160 code / 128 math / 96 sci_chat (scales proportionally if target_seqs != 384)
    n_code_t = int(round(target_seqs * (160.0 / 384.0)))
    n_math_t = int(round(target_seqs * (128.0 / 384.0)))
    n_sci_t = target_seqs - n_code_t - n_math_t
    domain_targets = {"harmony_code": n_code_t, "harmony_math": n_math_t, "harmony_sci_chat": n_sci_t}
    raw_quotas = {
        "harmony_code": int(round(raw_prompts * (220.0 / 520.0))),
        "harmony_math": int(round(raw_prompts * (172.0 / 520.0))),
        "harmony_sci_chat": raw_prompts - int(round(raw_prompts * (220.0 / 520.0))) - int(round(raw_prompts * (172.0 / 520.0))),
    }
    prompt_pools, source_counts = _source_onpolicy_prompts(prep_dir, cpu_dir, forbidden_idx, raw_quotas)
    roll_jobs: List[Tuple[str, str]] = []
    for dom in ("harmony_code", "harmony_math", "harmony_sci_chat"):
        for p in prompt_pools[dom]:
            roll_jobs.append((dom, p))
    print(
        f"[e20-onpolicy-prep] Sourced {len(roll_jobs)} zero-leak prompts "
        f"({ {d: len(v) for d, v in prompt_pools.items()} }, sources={source_counts})",
        flush=True,
    )
    for d, q in domain_targets.items():
        assert len(prompt_pools[d]) >= q, (
            f"Domain {d} sourced only {len(prompt_pools[d])} prompts < target {q} "
            f"(sources={source_counts}); aborting fail-fast before llama-server boot!"
        )

    # 2. Boot stock llama-server serving Stage 2 student GGUF and generate T=0.6 rollouts
    t_roll = time.time()
    srv, log_path = _start_llama_server_e20(
        student_gguf, port=port, ctx_size=3072, parallel=parallel, threads_http=16, reasoning_effort="low", ngl=99,
    )
    raw_results: List[Tuple[str, List[int], List[int], str]] = []
    eval_tok_seqs: List[List[int]] = []
    bos_id: Optional[int] = None
    roll_errors = 0
    server_stopped = False
    try:
        bos_id = _get_bos_id(port)

        # Tokenize forbidden eval texts FIRST on fresh warm server so 12-gram leak audit runs even if rollouts abort!
        tok_client = _KeepAliveClient(port=port, timeout=120.0)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as tok_ex:
                eval_tok_seqs = [
                    toks for toks in tok_ex.map(lambda s: tok_client.tokenize(s, add_special=True, parse_special=False), eval_forbidden_texts)
                    if len(toks) >= 12
                ]
        finally:
            tok_client.close_all()

        def _roll_one(item: Tuple[str, str]) -> Tuple[str, List[int], List[int], str]:
            dom, user_msg = item
            p_str = _apply_template_server(port, user_msg, reasoning_effort="low")
            pt, gt, content = _complete_tokens_one(
                port, p_str, n_predict=n_predict,
                temperature=temperature, top_p=top_p, top_k=top_k, bos_id=bos_id,
            )
            return dom, pt, gt, content

        print(f"[e20-onpolicy-prep] Rolling out {len(roll_jobs)} student T={temperature} trajectories (par={parallel}, ctx=3072)...", flush=True)
        aborted = False
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=parallel)
        try:
            active_futs = {ex.submit(_roll_one, j) for j in roll_jobs}
            while active_futs:
                if time.time() >= deadline_ts - 180:
                    aborted = True
                    for rem_f in active_futs:
                        rem_f.cancel()
                    print(
                        f"[e20-onpolicy-prep] Deadline guard triggered during rollouts at "
                        f"{len(raw_results)}/{len(roll_jobs)} (errors={roll_errors})",
                        flush=True,
                    )
                    break
                done_futs, active_futs = concurrent.futures.wait(
                    active_futs, timeout=2.0, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_futs:
                    try:
                        raw_results.append(fut.result())
                    except Exception as exc:
                        roll_errors += 1
                        if roll_errors <= 10:
                            print(f"[e20-onpolicy-prep] WARNING rollout error #{roll_errors}: {exc}", flush=True)
        finally:
            if aborted and not server_stopped:
                _stop_llama_server(srv, log_path, dump_tail=False)
                server_stopped = True
            ex.shutdown(wait=(not aborted), cancel_futures=True)
    except Exception:
        if not server_stopped:
            _stop_llama_server(srv, log_path, dump_tail=True)
            server_stopped = True
        raise
    else:
        if not server_stopped:
            _stop_llama_server(srv, log_path, dump_tail=False)
            server_stopped = True

    roll_s = round(time.time() - t_roll, 2)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Apply Rules R1-R4 prefix truncation, drop < 128 gen tokens, pack to seq_len with valid_mask
    pad_id = int(bos_id if bos_id is not None else 0)
    r_counts: Dict[str, int] = {"R1_short_repeat": 0, "R2_window_flood": 0, "R3_long_cycle": 0, "R4_numeric_spiral": 0}
    dropped_short = 0
    candidates: List[Dict[str, Any]] = []

    def _decode_toks(toks: Sequence[int]) -> List[str]:
        return _decode_bpe_tokens(toks, tokenizer_tokens)

    for dom, pt, gt, _content in raw_results:
        tok_texts = _decode_toks(gt)
        gen_text = "".join(tok_texts)
        cut_idx, reason = detect_onpolicy_repeat_onset(gt, gen_text, token_texts=tok_texts)
        was_trunc = cut_idx is not None
        if was_trunc:
            r_counts[reason] = r_counts.get(reason, 0) + 1
            gt_clean = gt[:cut_idx]
        else:
            gt_clean = gt
        if len(gt_clean) < min_gen_tokens:
            dropped_short += 1
            continue

        full_seq = list(pt) + list(gt_clean)
        if len(full_seq) > seq_len:
            if was_trunc:
                # NEVER strip BOS + problem statement completely!
                if len(pt) <= 512:
                    pt_kept = list(pt[: min(len(pt), 384)])
                    gt_budget = seq_len - len(pt_kept)
                    gt_kept = list(gt_clean[-gt_budget:])
                elif len(pt) + min_gen_tokens <= seq_len:
                    pt_kept = list(pt)
                    gt_budget = seq_len - len(pt_kept)
                    gt_kept = list(gt_clean[-gt_budget:])
                else:
                    pt_kept = list(pt[: min(len(pt), 384)])
                    gt_budget = seq_len - len(pt_kept)
                    gt_kept = list(gt_clean[-gt_budget:])
                full_seq = pt_kept + gt_kept
                eff_prompt_len = len(pt_kept)
            else:
                full_seq = full_seq[:seq_len]
                eff_prompt_len = min(len(pt), seq_len)
        else:
            eff_prompt_len = len(pt)

        if len(full_seq) - eff_prompt_len < min_gen_tokens:
            dropped_short += 1
            continue

        valid_len = len(full_seq)
        padded = full_seq + [pad_id] * (seq_len - valid_len)
        candidates.append({
            "domain": dom,
            "domain_id": E19_DOMAIN_IDS[dom],
            "raw_seq": full_seq,
            "padded_seq": padded,
            "valid_len": valid_len,
            "prompt_len": eff_prompt_len,
            "was_truncated_onset": was_trunc,
            "onset_reason": reason,
        })

    # 4. Strict post-tokenization 12-gram + 48-char zero-leak check vs val_128 + val_64 + ALL 14,215 eval items
    cand_raw_seqs = [c["raw_seq"] for c in candidates]
    surv_idx_1, leak_vs_val, info_vs_val = filter_leaked_train_seqs(
        cand_raw_seqs, val_ref_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=4,
    ) if (cand_raw_seqs and val_ref_seqs) else (list(range(len(candidates))), [], {"n_dropped": 0})
    surv_cands_1 = [candidates[i] for i in surv_idx_1]
    surv_seqs_1 = [c["raw_seq"] for c in surv_cands_1]

    surv_idx_2, leak_vs_eval, info_vs_eval = filter_leaked_train_seqs(
        surv_seqs_1, eval_tok_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=20,
    ) if (surv_seqs_1 and eval_tok_seqs) else (list(range(len(surv_cands_1))), [], {"n_dropped": 0})
    clean_cands = [surv_cands_1[i] for i in surv_idx_2]
    del eval_tok_seqs
    gc.collect()

    picked = select_onpolicy_pool(clean_cands, domain_targets, max_trunc_frac=max_trunc_frac)
    n_final = len(picked)
    n_trunc_final = sum(1 for c in picked if c["was_truncated_onset"])
    assert n_final >= int(0.85 * target_seqs), (
        f"Too few clean on-policy sequences survived filtering: {n_final} < {int(0.85 * target_seqs)} "
        f"(85% of target_seqs={target_seqs}, roll_errors={roll_errors})"
    )
    assert n_trunc_final <= max_trunc_frac * n_final + 1e-9, (
        f"Realized truncated-onset fraction exceeded cap: {n_trunc_final}/{n_final} > {max_trunc_frac}"
    )
    print(
        f"[e20-onpolicy-prep] Selected {n_final}/{target_seqs} clean seqs "
        f"(truncated_onset={n_trunc_final} [{100.0*n_trunc_final/n_final:.1f}%], dropped_short={dropped_short}, "
        f"roll_errors={roll_errors}, leak_val={len(leak_vs_val)}, leak_eval={len(leak_vs_eval)}, R1-R4={r_counts})",
        flush=True,
    )

    if time.time() >= deadline_ts:
        raise TimeoutError(f"Deadline exceeded before BF16 teacher extraction ({time.time()-t0:.1f}s >= {work_s}s)")

    # 5. Load BF16 teacher & extract exact Top-128 + Tail + FP16 centered top10_logits (prep_v3_gpu schema!)
    t_teach = time.time()
    device = torch.device("cuda")
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    topk = 128
    k10 = 10

    ids_all = torch.tensor([c["padded_seq"] for c in picked], dtype=torch.long)
    dom_all = torch.tensor([c["domain_id"] for c in picked], dtype=torch.long)
    valid_lens = torch.tensor([c["valid_len"] for c in picked], dtype=torch.int32)
    prompt_lens = torch.tensor([c["prompt_len"] for c in picked], dtype=torch.int32)
    valid_mask = torch.zeros((n_final, seq_len - 1), dtype=torch.bool)
    for i, c in enumerate(picked):
        v_trans = max(0, min(seq_len - 1, int(c["valid_len"]) - 1))
        valid_mask[i, :v_trans] = True
    is_on_policy = torch.ones((n_final,), dtype=torch.uint8)
    was_trunc_t = torch.tensor([1 if c["was_truncated_onset"] else 0 for c in picked], dtype=torch.uint8)

    t_idx = torch.empty((n_final, seq_len - 1, topk), dtype=torch.int32)
    t_prob = torch.empty((n_final, seq_len - 1, topk), dtype=torch.float16)
    t_tail = torch.empty((n_final, seq_len - 1), dtype=torch.float16)
    t_top10 = torch.empty((n_final, seq_len - 1, k10), dtype=torch.float16)

    bs = 8
    with torch.no_grad():
        for i in range(0, n_final, bs):
            z_teacher = teacher(ids_all[i : i + bs].to(device))[:, :-1, :]
            probs = F.softmax(z_teacher.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            z_t10 = z_teacher.gather(-1, ti[..., :k10]).float()
            top10_c = (z_t10 - z_t10.mean(dim=-1, keepdim=True)).to(torch.float16)
            t_idx[i : i + bs] = ti.to(torch.int32).cpu()
            t_prob[i : i + bs] = tv.to(torch.float16).cpu()
            t_tail[i : i + bs] = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu()
            t_top10[i : i + bs] = top10_c.cpu()

    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    teach_s = round(time.time() - t_teach, 2)

    payload = {
        "input_ids": ids_all,
        "domain_ids": dom_all,
        "top_idx": t_idx,
        "top_prob": t_prob,
        "tail_prob": t_tail,
        "top10_logits": t_top10,
        "valid_mask": valid_mask,
        "valid_len": valid_lens,
        "prompt_len": prompt_lens,
        "is_on_policy": is_on_policy,
        "was_truncated_onset": was_trunc_t,
    }
    torch.save(payload, out_dir / "onpolicy_targets.pt")

    dom_comp = {d: sum(1 for c in picked if c["domain"] == d) for d in domain_targets}
    meta = {
        "stage": "e20_onpolicy_prep",
        "student_gguf": str(student_gguf),
        "bf16_gguf": str(bf16_path),
        "seq_len": seq_len,
        "n_raw_rollouts": len(raw_results),
        "n_final": n_final,
        "target_seqs": target_seqs,
        "domain_composition": dom_comp,
        "n_truncated_onset": n_trunc_final,
        "truncated_onset_frac": round(n_trunc_final / max(1, n_final), 4),
        "max_trunc_frac": max_trunc_frac,
        "dropped_short": dropped_short,
        "rollout_errors": roll_errors,
        "onset_rule_counts": r_counts,
        "mean_valid_len": round(float(valid_lens.float().mean().item()), 2),
        "valid_token_frac": round(float(valid_mask.float().mean().item()), 4),
        "source_counts": source_counts,
        "leak_audit": {
            "val128_n": val128_n,
            "val64_n": val64_n,
            "vs_val128_val64": info_vs_val,
            "vs_eval_14215": info_vs_eval,
        },
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "n_predict": n_predict},
        "timings_s": {
            "rollouts_and_tok": roll_s,
            "teacher_extract": teach_s,
            "wall": round(time.time() - t0, 2),
        },
    }
    (out_dir / "onpolicy_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[e20-onpolicy-prep] COMPLETE in {meta['timings_s']['wall']}s | "
        f"saved {n_final} seqs ({dom_comp}, trunc_onset={n_trunc_final} [{100.0*meta['truncated_onset_frac']:.1f}%])",
        flush=True,
    )


def _build_hard_smoke_stage_a_jobs(benches: Dict[str, Any]) -> List[Tuple[str, int, int, str]]:
    """Stage A fail-fast stress loop suite (36 gens): he 145x8, he 39x8, he 116x4, mmlu {66,140,151,170}x4."""
    jobs: List[Tuple[str, int, int, str]] = []
    for idx, reps in ((145, 8), (39, 8), (116, 4)):
        p = _format_bench_prompt("he", benches["humaneval"][idx])
        for sid in range(reps):
            jobs.append(("he", idx, sid, p))
    for idx in (66, 140, 151, 170):
        p = _format_bench_prompt("mmlu", benches["mmlu_pro_stem"][idx])
        for sid in range(4):
            jobs.append(("mmlu", idx, sid, p))
    return jobs


def _build_hard_smoke_stage_b_jobs(benches: Dict[str, Any]) -> List[Tuple[str, int, int, str]]:
    """Stage B stratified broad smoke (96 gens): MATH-32, MMLU-32 (>=10 engineering [170..199] + 22 other), HE-32."""
    math_idxs = [int(i * len(benches["math500"]) // 32) for i in range(32)]
    eng_pool = list(range(170, min(200, len(benches["mmlu_pro_stem"]))))
    eng_idxs = [eng_pool[int(i * len(eng_pool) // 10)] for i in range(10)]
    other_pool = list(range(0, min(170, len(benches["mmlu_pro_stem"]))))
    other_idxs = [other_pool[int(i * len(other_pool) // 22)] for i in range(22)]
    mmlu_idxs = eng_idxs + other_idxs
    he_idxs = [int(i * len(benches["humaneval"]) // 32) for i in range(32)]

    # Order longest-first: MMLU engineering first, then MATH, MMLU other, HE
    jobs: List[Tuple[str, int, int, str]] = []
    for idx in eng_idxs:
        jobs.append(("mmlu", idx, 0, _format_bench_prompt("mmlu", benches["mmlu_pro_stem"][idx])))
    for idx in math_idxs:
        jobs.append(("math", idx, 0, _format_bench_prompt("math", benches["math500"][idx])))
    for idx in other_idxs:
        jobs.append(("mmlu", idx, 0, _format_bench_prompt("mmlu", benches["mmlu_pro_stem"][idx])))
    for idx in he_idxs:
        jobs.append(("he", idx, 0, _format_bench_prompt("he", benches["humaneval"][idx])))
    return jobs


def run_e20_hard_smoke(
    gguf_path: Union[str, Path],
    llama_server_bin: str = "",
    out_dir: Union[str, Path] = "",
    bench_cache_dir: Union[str, Path] = "",
    seed: int = 42,
    deadline_ts: Optional[float] = None,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    port: int = 18964,
    parallel: int = 64,
) -> Dict[str, Any]:
    """132-gen Hard Smoke Gate (Stage A: 36 fail-fast stress gens -> Stage B: 96 broad stratified gens)."""
    t0 = time.time()
    gguf_p = Path(gguf_path)
    out_p = Path(out_dir) if str(out_dir).strip() else gguf_p.parent
    out_p.mkdir(parents=True, exist_ok=True)
    eff_cache = cache_dir if (cache_dir is not None and str(cache_dir).strip()) else (bench_cache_dir if str(bench_cache_dir).strip() else "/results/cache")
    cache_p = Path(eff_cache)
    if cache_p.name == "benchmarks" and (cache_p / "humaneval_test.json").exists():
        cache_p = cache_p.parent
    benches = _load_eval_benchmarks(cache_p)

    stage_a_jobs = _build_hard_smoke_stage_a_jobs(benches)
    stage_b_jobs = _build_hard_smoke_stage_b_jobs(benches)
    assert len(stage_a_jobs) == 36 and len(stage_b_jobs) == 96

    eff_par = max(1, int(parallel))
    srv, log_path = _start_llama_server_e20(
        gguf_p, port=int(port), ctx_size=10240, parallel=eff_par, threads_http=16,
        reasoning_effort="low", ngl=99, llama_server_bin=llama_server_bin,
    )
    recs_a: List[Dict[str, Any]] = []
    recs_b: List[Dict[str, Any]] = []
    aborted_stage_a = False
    deadline_hit = False
    try:
        t_a = time.time()
        print(f"[e20-hard-smoke] Stage A (36 fail-fast stress gens, max_tok=4096) on {gguf_p.name}...", flush=True)
        recs_a = _run_chat_and_health_batch(
            int(port), stage_a_jobs, arm_name="stage_a", max_tokens=4096,
            temperature=0.6, top_p=0.95, top_k=40, seed_base=seed, parallel=min(36, eff_par),
            deadline_ts=deadline_ts,
        )
        sum_a = _summarize_arm_recs(recs_a)
        sum_a["wall_s"] = round(time.time() - t_a, 2)
        print(
            f"[e20-hard-smoke] Stage A done in {sum_a['wall_s']}s | loops={sum_a['n_loops']} "
            f"truncs={sum_a['n_truncs']} reasons={sum_a['loop_reasons']}",
            flush=True,
        )

        if sum_a["n_loops"] > 0 or sum_a["n_truncs"] > 0:
            aborted_stage_a = True
            print("[e20-hard-smoke] Stage A FAILED — aborting Stage B immediately!", flush=True)
        elif deadline_ts is not None and (deadline_ts - time.time()) < 240.0:
            deadline_hit = True
            print(
                f"[e20-hard-smoke] Insufficient budget before Stage B ({deadline_ts - time.time():.1f}s < 240s) — stopping cleanly!",
                flush=True,
            )
        else:
            t_b = time.time()
            print(f"[e20-hard-smoke] Stage B (96 stratified broad gens, max_tok=8192) on warm server...", flush=True)
            recs_b = _run_chat_and_health_batch(
                int(port), stage_b_jobs, arm_name="stage_b", max_tokens=8192,
                temperature=0.6, top_p=0.95, top_k=40, seed_base=seed + 30000, parallel=eff_par,
                deadline_ts=deadline_ts,
            )
            if len(recs_b) < len(stage_b_jobs):
                deadline_hit = True
            sum_b = _summarize_arm_recs(recs_b)
            sum_b["wall_s"] = round(time.time() - t_b, 2)
            print(
                f"[e20-hard-smoke] Stage B done in {sum_b['wall_s']}s | completed={len(recs_b)}/{len(stage_b_jobs)} "
                f"loops={sum_b['n_loops']} truncs={sum_b['n_truncs']} reasons={sum_b['loop_reasons']}",
                flush=True,
            )
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    stage_b_scores: Optional[Dict[str, Any]] = None
    if recs_b:
        math_ok = math_n = mmlu_ok = mmlu_n = 0
        he_recs_b: List[Dict[str, Any]] = []
        for r in recs_b:
            if r["task"] == "math":
                math_n += 1
                gold = str(benches["math500"][r["idx"]]["answer"])
                pred = extract_math_boxed(r["content"]) or extract_math_boxed(r["reasoning_content"])
                if pred is not None and (pred == extract_math_boxed(f"\\boxed{{{gold}}}") or math_answers_equiv_v2(pred, gold)):
                    math_ok += 1
            elif r["task"] == "mmlu":
                mmlu_n += 1
                gold = str(benches["mmlu_pro_stem"][r["idx"]]["answer"]).strip().upper()
                pred_l = _extract_mc_letter_v2(r["content"]) or _extract_mc_letter_v2(r["reasoning_content"])
                if pred_l == gold:
                    mmlu_ok += 1
            elif r["task"] == "he":
                he_recs_b.append(r)
        he_args = [
            (
                benches["humaneval"][r["idx"]]["prompt"],
                r["content"],
                benches["humaneval"][r["idx"]]["test"],
                benches["humaneval"][r["idx"]]["entry_point"],
            )
            for r in he_recs_b
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            he_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), he_args))
        he_ok = sum(1 for x in he_flags if x)
        stage_b_scores = {
            "math32_ok": math_ok,
            "math32_n": math_n,
            "math32_pct": round(100.0 * math_ok / max(1, math_n), 2),
            "mmlu32_ok": mmlu_ok,
            "mmlu32_n": mmlu_n,
            "mmlu32_pct": round(100.0 * mmlu_ok / max(1, mmlu_n), 2),
            "he32_ok": he_ok,
            "he32_n": len(he_recs_b),
            "he32_pct": round(100.0 * he_ok / max(1, len(he_recs_b)), 2),
        }

    all_recs = recs_a + recs_b
    total_loops = sum(1 for r in all_recs if r["is_loop"])
    total_truncs = sum(1 for r in all_recs if r["is_truncated"])
    passed = (not aborted_stage_a) and (not deadline_hit) and len(all_recs) == 132 and total_loops == 0 and total_truncs == 0

    resp_gz = out_p / "e20_smoke_responses.jsonl.gz"
    with gzip.open(resp_gz, "wt", encoding="utf-8") as gf:
        for r in all_recs:
            gf.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: Dict[str, Any] = {
        "stage": "e20_hard_smoke",
        "gguf": gguf_p.name,
        "pass": passed,
        "passed": passed,
        "aborted_after_stage_a": aborted_stage_a,
        "deadline_hit": deadline_hit,
        "n_completed": len(all_recs),
        "n_expected": 132,
        "total_loops": total_loops,
        "total_truncs": total_truncs,
        "stage_a": sum_a,
        "stage_b": _summarize_arm_recs(recs_b) if recs_b else None,
        "stage_b_scores": stage_b_scores,
        "responses_path": str(resp_gz),
        "wall_s": round(time.time() - t0, 2),
    }
    (out_p / "e20_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[e20-hard-smoke] {'PASS' if passed else 'FAIL'} in {summary['wall_s']}s | "
        f"completed={len(all_recs)}/132 total_loops={total_loops} total_truncs={total_truncs}",
        flush=True,
    )
    return summary
