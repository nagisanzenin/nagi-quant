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
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    E19_DOMAIN_NAMES,
    TextDedupIndex,
    _KeepAliveClient,
    _apply_template_server,
    _build_ctrl_boundary_mask,
    _chat_one_full,
    _complete_tokens_one,
    _discover_ctrl_token_ids,
    _get_bos_id,
    _map_stem_subject,
    _tokenize_special,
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


class _HealthBatchRecords(list):
    """List of completed generation records carrying anti-censoring batch stats on `.stats`."""

    def __init__(self, items: Sequence[Dict[str, Any]], stats: Dict[str, Any]) -> None:
        super().__init__(items)
        self.stats: Dict[str, Any] = stats


_TASK_SEED_OFFSETS: Dict[str, int] = {
    "he": 0,
    "mmlu": 100000,
    "math": 200000,
    "ood_math": 300000,
    "ood_code": 400000,
    "ood_probe": 500000,
}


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
    require_complete: bool = False,
    return_stats: bool = False,
) -> Any:
    def _one(pos_item: Tuple[int, Tuple[str, int, int, str]]) -> Tuple[int, Dict[str, Any]]:
        pos, (task, idx, sid, prompt) = pos_item
        task_off = _TASK_SEED_OFFSETS.get(task, 200000)
        req_seed = seed_base + task_off + idx * 1009 + sid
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

    n_expected = len(jobs)
    if n_expected == 0:
        empty_stats = _summarize_arm_recs(
            [], n_expected=0, require_complete=require_complete, missing_jobs=[]
        )
        res_empty = _HealthBatchRecords([], stats=empty_stats)
        return (res_empty, empty_stats) if return_stats else res_empty

    workers = max(1, min(int(parallel), n_expected))
    results_by_pos: Dict[int, Dict[str, Any]] = {}
    slot_errors: Dict[int, str] = {}
    aborted = False
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        fut_to_pos = {ex.submit(_one, (pos, item)): pos for pos, item in enumerate(jobs)}
        active = set(fut_to_pos.keys())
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
                pos_f = fut_to_pos[fut]
                try:
                    pos, rec = fut.result()
                    results_by_pos[pos] = rec
                except Exception as exc:
                    if (stop_flag is not None and stop_flag[0]) or (deadline_ts is not None and time.time() >= deadline_ts):
                        aborted = True
                        continue
                    if require_complete:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        slot_errors[pos_f] = err_msg
                        tk_e, idx_e, sid_e, _ = jobs[pos_f]
                        print(
                            f"[{arm_name}] WARNING slot error ({tk_e}, idx={idx_e}, sid={sid_e}): {err_msg}",
                            flush=True,
                        )
                        continue
                    raise
    finally:
        ex.shutdown(wait=(not aborted), cancel_futures=True)

    recs = [results_by_pos[pos] for pos in sorted(results_by_pos)]
    missing_jobs: List[Dict[str, Any]] = [
        {
            "arm": arm_name,
            "task": jobs[pos][0],
            "idx": int(jobs[pos][1]),
            "sample_id": int(jobs[pos][2]),
            **({"error": slot_errors[pos]} if pos in slot_errors else {}),
        }
        for pos in range(n_expected)
        if pos not in results_by_pos
    ]

    if recs:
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
                    if (stop_flag is not None and stop_flag[0]) or (
                        deadline_ts is not None and time.time() >= deadline_ts + 20.0
                    ):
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

    stats = _summarize_arm_recs(
        recs,
        n_expected=n_expected,
        require_complete=require_complete,
        missing_jobs=missing_jobs,
    )
    res_obj = _HealthBatchRecords(recs, stats=stats)
    return (res_obj, stats) if return_stats else res_obj


def _summarize_arm_recs(
    recs: Sequence[Dict[str, Any]],
    *,
    n_expected: Optional[int] = None,
    require_complete: bool = False,
    missing_jobs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    prev_stats = getattr(recs, "stats", None)
    n_completed = len(recs)
    if n_expected is None:
        if isinstance(prev_stats, Mapping) and "n_expected" in prev_stats:
            n_exp = int(prev_stats["n_expected"])
        else:
            n_exp = n_completed
    else:
        n_exp = max(n_completed, int(n_expected))

    if missing_jobs is None and isinstance(prev_stats, Mapping):
        miss_list = list(prev_stats.get("missing_jobs") or [])
    else:
        miss_list = list(missing_jobs or [])

    req_comp = bool(require_complete or (isinstance(prev_stats, Mapping) and prev_stats.get("require_complete", False)))
    n_missing = max(0, n_exp - n_completed)
    missing_runaways = n_missing
    complete_ok = (n_missing == 0)

    n_loops_completed = sum(1 for r in recs if r["is_loop"])
    n_truncs_completed = sum(1 for r in recs if r["is_truncated"])
    cts = [int(r["completion_tokens"]) for r in recs]
    by_item: Dict[str, Dict[str, Any]] = {}
    reason_counts: Dict[str, int] = {"16gram": 0, "motif": 0, "arithmetic_spiral": 0}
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

    if missing_runaways > 0:
        reason_counts["missing_runaway"] = missing_runaways
        for mj in miss_list:
            key = f"{mj['task']}_{mj['idx']}"
            ent = by_item.setdefault(key, {"n": 0, "loops": 0, "truncs": 0, "reasons": {}})
            ent["missing"] = ent.get("missing", 0) + 1
            if req_comp:
                ent["loops"] += 1
                ent["truncs"] += 1
                ent["reasons"]["missing_runaway"] = ent["reasons"].get("missing_runaway", 0) + 1

    n_loops = n_loops_completed + (missing_runaways if req_comp else 0)
    n_truncs = n_truncs_completed + (missing_runaways if req_comp else 0)

    return {
        "n": n_completed,
        "n_expected": n_exp,
        "n_completed": n_completed,
        "n_missing": n_missing,
        "missing_runaways": missing_runaways,
        "complete_ok": complete_ok,
        "require_complete": req_comp,
        "n_loops": n_loops,
        "n_loops_completed": n_loops_completed,
        "n_truncs": n_truncs,
        "n_truncs_completed": n_truncs_completed,
        "loop_reasons": reason_counts,
        "by_item": by_item,
        "missing_jobs": miss_list,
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
    "Solve the following challenging math problem with full step-by-step derivation, checking all cases carefully, and put your final answer in \\boxed{}.\n\n",
    "Solve the following university-level STEM problem step by step, showing all equations, derivations, units, and boundary checks clearly.\n\n",
    "Design and implement a complete Python solution with complexity analysis, edge-case reasoning, and clean well-structured code.\n\n",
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
    ctx_size = max(3584, int(seq_len) + 1536)
    srv, log_path = _start_llama_server_e20(
        student_gguf, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16, reasoning_effort="low", ngl=99,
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

        print(
            f"[e20-onpolicy-prep] Rolling out {len(roll_jobs)} student T={temperature} trajectories "
            f"(par={parallel}, ctx={ctx_size})...",
            flush=True,
        )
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
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "n_predict": n_predict, "ctx_size": ctx_size, "parallel": parallel},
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
    sum_b: Optional[Dict[str, Any]] = None
    aborted_stage_a = False
    deadline_hit = False
    try:
        t_a = time.time()
        print(f"[e20-hard-smoke] Stage A (36 fail-fast stress gens, max_tok=4096) on {gguf_p.name}...", flush=True)
        recs_a = _run_chat_and_health_batch(
            int(port), stage_a_jobs, arm_name="stage_a", max_tokens=4096,
            temperature=0.6, top_p=0.95, top_k=40, seed_base=seed, parallel=min(36, eff_par),
            deadline_ts=deadline_ts, require_complete=True,
        )
        sum_a = _summarize_arm_recs(recs_a, n_expected=len(stage_a_jobs), require_complete=True)
        sum_a["wall_s"] = round(time.time() - t_a, 2)
        print(
            f"[e20-hard-smoke] Stage A done in {sum_a['wall_s']}s | completed={sum_a['n_completed']}/{sum_a['n_expected']} "
            f"loops={sum_a['n_loops']} truncs={sum_a['n_truncs']} missing={sum_a['n_missing']} reasons={sum_a['loop_reasons']}",
            flush=True,
        )

        if sum_a["n_loops"] > 0 or sum_a["n_truncs"] > 0 or not sum_a["complete_ok"]:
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
                deadline_ts=deadline_ts, require_complete=True,
            )
            sum_b = _summarize_arm_recs(recs_b, n_expected=len(stage_b_jobs), require_complete=True)
            if not sum_b["complete_ok"]:
                deadline_hit = True
            sum_b["wall_s"] = round(time.time() - t_b, 2)
            print(
                f"[e20-hard-smoke] Stage B done in {sum_b['wall_s']}s | completed={sum_b['n_completed']}/{sum_b['n_expected']} "
                f"loops={sum_b['n_loops']} truncs={sum_b['n_truncs']} missing={sum_b['n_missing']} reasons={sum_b['loop_reasons']}",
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

    all_recs = list(recs_a) + list(recs_b)
    missing_runaways = int(sum_a["missing_runaways"]) + (int(sum_b["missing_runaways"]) if sum_b is not None else 0)
    total_loops = int(sum_a["n_loops"]) + (int(sum_b["n_loops"]) if sum_b is not None else 0)
    total_truncs = int(sum_a["n_truncs"]) + (int(sum_b["n_truncs"]) if sum_b is not None else 0)
    passed = (
        (not aborted_stage_a)
        and (not deadline_hit)
        and missing_runaways == 0
        and len(all_recs) == 132
        and total_loops == 0
        and total_truncs == 0
    )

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
        "n_missing": 132 - len(all_recs) if (not aborted_stage_a) else int(sum_a["n_missing"]),
        "missing_runaways": missing_runaways,
        "complete_ok": (not aborted_stage_a) and (not deadline_hit) and len(all_recs) == 132,
        "total_loops": total_loops,
        "total_truncs": total_truncs,
        "stage_a": sum_a,
        "stage_b": sum_b,
        "stage_b_scores": stage_b_scores,
        "responses_path": str(resp_gz),
        "wall_s": round(time.time() - t0, 2),
    }
    (out_p / "e20_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[e20-hard-smoke] {'PASS' if passed else 'FAIL'} in {summary['wall_s']}s | "
        f"completed={len(all_recs)}/132 total_loops={total_loops} total_truncs={total_truncs} "
        f"missing_runaways={missing_runaways}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# E21: Zero-Leak Long-CoT 2048 Prep & 192-Gen OOD Selection Gate (J_OOD)
# ---------------------------------------------------------------------------

_E21_MAX_GGUF_BYTES = 10_737_418_240
_E21_FW_MAX_CAP = 8.6342
_E21_DOMAIN_ORDER: Tuple[str, ...] = (
    "fineweb",
    "college_stem",
    "harmony_math",
    "harmony_code",
    "harmony_sci_chat",
)
_E21_UNSLOTH_BETA_FALLBACK: Dict[str, float] = {
    "fineweb": 0.97367,
    "college_stem": 0.98318,
    "harmony_math": 0.96768,
    "harmony_code": 0.97514,
    "harmony_sci_chat": 0.95309,
}
_E21_DOMAIN_BETA_FLAT_KEYS: Dict[str, Tuple[str, ...]] = {
    "fineweb": ("beta_top10_fw", "beta_top10_fineweb"),
    "college_stem": ("beta_top10_stem", "beta_top10_college_stem"),
    "harmony_math": ("beta_top10_math", "beta_top10_harmony_math"),
    "harmony_code": ("beta_top10_code", "beta_top10_harmony_code"),
    "harmony_sci_chat": ("beta_top10_sci", "beta_top10_harmony_sci_chat"),
}


def _resolve_bf16_gguf(bf16_dir_or_file: str, cache_dir: Path) -> Path:
    raw = str(bf16_dir_or_file or "").strip()
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
        if p.is_dir():
            for cand in (p / BF16_FILE, p / "glimmer_ggufs" / BF16_FILE):
                if cand.exists():
                    return cand
            matches = sorted(p.glob("*BF16*.gguf"))
            if matches:
                return matches[0]
    return _download_cached(BF16_REPO, BF16_FILE, cache_dir)


def _complete_tokens_one_detailed(
    port: int,
    prompt_str: str,
    *,
    n_predict: int = 2048,
    temperature: float = 0.2,
    top_p: float = 0.95,
    top_k: int = 40,
    bos_id: Optional[int] = None,
) -> Tuple[List[int], List[int], str, str]:
    """Run `/completion` returning exact `(prompt_toks, gen_toks, content, finish_reason)`."""
    p_toks = _tokenize_special(port, prompt_str, add_special=False, parse_special=True)
    if bos_id is not None and (not p_toks or p_toks[0] != bos_id):
        p_toks = [bos_id] + p_toks
    payload = json.dumps({
        "prompt": p_toks,
        "n_predict": int(n_predict),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "return_tokens": True,
        "special": True,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_toks = data.get("tokens") or []
    gen_toks = [int(t["id"] if isinstance(t, dict) else t) for t in raw_toks]
    content = str(data.get("content") or "")
    if not gen_toks and content:
        gen_toks = _tokenize_special(port, content, add_special=False, parse_special=True)
    if data.get("stopped_eos") and data.get("stopping_word"):
        sw_toks = _tokenize_special(port, str(data["stopping_word"]), add_special=False, parse_special=True)
        if sw_toks and (not gen_toks or gen_toks[-len(sw_toks):] != sw_toks):
            gen_toks.extend(sw_toks)
    stop_type = str(data.get("stop_type") or "").strip().lower()
    if data.get("stopped_limit") or stop_type == "limit":
        finish_reason = "length"
    elif data.get("stopped_eos") or stop_type in ("eos", "word"):
        finish_reason = "stop"
    else:
        finish_reason = "length" if len(gen_toks) >= int(n_predict) else "stop"
    return p_toks, gen_toks, content, finish_reason


def _load_e21_forbidden_bundle(
    prep_dir: Path,
    cache_dir: Path,
    tokenizer_tokens: Optional[Sequence[str]] = None,
    *,
    val64_dir: str = "",
    include_prep_v3_train: bool = True,
    longcot_prompts_path: str = "",
    ood_suite_path: str = "",
) -> Tuple[TextDedupIndex, List[str], List[List[int]], Dict[str, int]]:
    """Build zero-leak dedup index & reference token seqs across ALL 14,215 eval items + val_128 + val_64 + prep_v3 + longcot + ood."""
    eval_forbidden_texts = _load_all_eval_forbidden_texts(cache_dir)
    extra_texts: List[str] = []
    ref_tok_seqs: List[List[int]] = []
    counts: Dict[str, int] = {
        "eval_items": len(eval_forbidden_texts),
        "val128": 0,
        "val64": 0,
        "prep_v3_train": 0,
        "longcot_prompts": 0,
        "ood_suite": 0,
    }

    def _add_pt_seqs(pt_path: Path, count_key: str, *, add_to_ref_tok: bool = True) -> None:
        if not pt_path.exists():
            return
        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        inner = raw["val"] if (isinstance(raw, dict) and "val" in raw and isinstance(raw["val"], dict)) else raw
        if not isinstance(inner, dict) or "input_ids" not in inner:
            return
        seqs = inner["input_ids"].tolist()
        counts[count_key] += len(seqs)
        if add_to_ref_tok:
            ref_tok_seqs.extend(seqs)
        if tokenizer_tokens:
            for seq in seqs:
                extra_texts.append("".join(_decode_bpe_tokens(seq, tokenizer_tokens)))

    _add_pt_seqs(prep_dir / "teacher_val_128.pt", "val128")

    val64_cands: List[Path] = []
    if str(val64_dir or "").strip():
        vd = Path(val64_dir)
        val64_cands.extend([vd / "teacher_val_jinja_64.pt", vd / "teacher_val_64.pt"])
    val64_cands.extend([
        prep_dir / "teacher_val_jinja_64.pt",
        prep_dir / "teacher_val_64.pt",
        prep_dir.parent / "sprint_jinja_prep_v2" / "teacher_val_jinja_64.pt",
        prep_dir.parent / "teacher_val_jinja_64.pt",
        prep_dir.parent / "teacher_val_64.pt",
    ])
    for v64_pt in val64_cands:
        if v64_pt.exists():
            _add_pt_seqs(v64_pt, "val64")
            break

    if include_prep_v3_train:
        # Exclude prep_v3_train prompts via TextDedupIndex without dumping 1,536 training assistant
        # trajectories into ref_tok_seqs (which falsely flags shared math/code CoT boilerplate).
        _add_pt_seqs(prep_dir / "teacher_train_v3.pt", "prep_v3_train", add_to_ref_tok=False)
        for cp in (
            prep_dir / "prep_v3_cpu.json",
            prep_dir.parent / "e19_prep_v3_cpu_v2" / "prep_v3_cpu.json",
            prep_dir.parent / "e19_prep_v3_cpu" / "prep_v3_cpu.json",
        ):
            if cp.exists():
                try:
                    cdata = json.loads(cp.read_text(encoding="utf-8"))
                    for grp in ("train_harmony_prompts", "val_harmony_prompts"):
                        mp = cdata.get(grp) or {}
                        if isinstance(mp, dict):
                            for lst in mp.values():
                                if isinstance(lst, list):
                                    extra_texts.extend(str(x) for x in lst)
                except Exception:
                    pass
                break

    if str(longcot_prompts_path or "").strip():
        lp = Path(longcot_prompts_path)
        if lp.is_dir():
            lp = lp / "longcot_prompts.json"
        if lp.exists():
            try:
                ldata = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(ldata, list):
                    l_items = [str(x) for x in ldata]
                elif isinstance(ldata, dict):
                    l_items = []
                    for k in ("all_prompts", "train_prompts", "val_prompts"):
                        v = ldata.get(k)
                        if isinstance(v, list):
                            l_items.extend(str(x) for x in v)
                else:
                    l_items = []
                counts["longcot_prompts"] = len(l_items)
                extra_texts.extend(l_items)
            except Exception:
                pass

    if str(ood_suite_path or "").strip():
        op = Path(ood_suite_path)
        if op.is_dir():
            op = op / "suite.json"
        if op.exists():
            try:
                odata = json.loads(op.read_text(encoding="utf-8"))
                o_items: List[str] = []
                if isinstance(odata, dict):
                    for gk in ("bucket1_math", "bucket2_code", "bucket3_probes"):
                        grp = odata.get(gk)
                        if isinstance(grp, list):
                            for it in grp:
                                if isinstance(it, dict):
                                    for fk in ("problem", "desc", "prompt"):
                                        val = str(it.get(fk) or "").strip()
                                        if val:
                                            o_items.append(val)
                                elif isinstance(it, str) and it.strip():
                                    o_items.append(it.strip())
                counts["ood_suite"] = len(o_items)
                extra_texts.extend(o_items)
                eval_forbidden_texts.extend(o_items)
            except Exception:
                pass

    all_clean_forbidden = [_strip_prompt_boilerplate(t) for t in eval_forbidden_texts] + [
        _strip_prompt_boilerplate(t) for t in extra_texts
    ]
    forbidden_idx = TextDedupIndex(all_clean_forbidden, min_match_chars=48)
    return forbidden_idx, eval_forbidden_texts, ref_tok_seqs, counts


@torch.no_grad()
def _extract_bf16_teacher_targets(
    teacher: Any,
    picked: Sequence[Dict[str, Any]],
    seq_len: int,
    ctrl_ids: Sequence[int],
    device: torch.device,
    *,
    topk: int = 128,
    k10: int = 10,
    bs: Optional[int] = None,
    is_on_policy_val: int = 0,
    is_longcot: bool = True,
) -> Dict[str, torch.Tensor]:
    """Batched BF16 teacher Top-128 + Tail + centered top10_logits extractor with full prep_v3/onpolicy/E21 keys."""
    n = len(picked)
    t_len = seq_len - 1
    eff_bs = int(bs) if bs is not None else (4 if seq_len >= 2048 else 8)
    clean_ctrl = sorted({int(t) for t in ctrl_ids if int(t) >= 200000})
    ctrl_t = torch.tensor(clean_ctrl, dtype=torch.long, device=device) if clean_ctrl else None

    ids_all = torch.tensor([c["padded_seq"] for c in picked], dtype=torch.long)
    dom_all = torch.tensor([int(c["domain_id"]) for c in picked], dtype=torch.long)
    valid_lens = torch.tensor([int(c["valid_len"]) for c in picked], dtype=torch.int32)
    prompt_lens = torch.tensor([int(c["prompt_len"]) for c in picked], dtype=torch.int32)
    valid_mask = torch.zeros((n, t_len), dtype=torch.bool)
    for i, c in enumerate(picked):
        v_trans = max(0, min(t_len, int(c["valid_len"]) - 1))
        valid_mask[i, :v_trans] = True

    t_idx = torch.empty((n, t_len, topk), dtype=torch.int32)
    t_prob = torch.empty((n, t_len, topk), dtype=torch.float16)
    t_logp = torch.empty((n, t_len, topk), dtype=torch.float16)
    t_tail = torch.empty((n, t_len), dtype=torch.float16)
    t_top10 = torch.empty((n, t_len, k10), dtype=torch.float16)
    ctrl_mask = torch.zeros((n, t_len), dtype=torch.bool)

    for i in range(0, n, eff_bs):
        x_b = ids_all[i : i + eff_bs].to(device)
        z_teacher = teacher(x_b)[:, :-1, :]
        probs = F.softmax(z_teacher.float(), dim=-1)
        tv, ti = torch.topk(probs, k=topk, dim=-1)
        z_t10 = z_teacher.gather(-1, ti[..., :k10]).float()
        top10_c = (z_t10 - z_t10.mean(dim=-1, keepdim=True)).to(torch.float16)

        if ctrl_t is not None and ctrl_t.numel() > 0:
            _, cm_b = _build_ctrl_boundary_mask(x_b[:, 1:], ti, ctrl_t)
            if cm_b is not None:
                ctrl_mask[i : i + eff_bs] = cm_b.cpu()
        else:
            cm_fallback = (x_b[:, 1:] >= 200000) | (ti[..., : min(4, topk)] >= 200000).any(dim=-1)
            ctrl_mask[i : i + eff_bs] = cm_fallback.cpu()

        t_idx[i : i + eff_bs] = ti.to(torch.int32).cpu()
        t_prob[i : i + eff_bs] = tv.to(torch.float16).cpu()
        t_logp[i : i + eff_bs] = torch.log(tv.clamp_min(1e-12)).to(torch.float16).cpu()
        t_tail[i : i + eff_bs] = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu()
        t_top10[i : i + eff_bs] = top10_c.cpu()

    ctrl_mask &= valid_mask
    is_on_policy = torch.full((n,), int(is_on_policy_val), dtype=torch.uint8)
    was_trunc_t = torch.tensor([1 if c.get("was_truncated_onset") else 0 for c in picked], dtype=torch.uint8)
    payload: Dict[str, torch.Tensor] = {
        "input_ids": ids_all,
        "valid_mask": valid_mask,
        "ctrl_mask": ctrl_mask,
        "domain_ids": dom_all,
        "domain_id": dom_all,
        "top_idx": t_idx,
        "top_prob": t_prob,
        "top_logp": t_logp,
        "tail_prob": t_tail,
        "tail_mass": t_tail,
        "top10_logits": t_top10,
        "valid_len": valid_lens,
        "prompt_len": prompt_lens,
        "is_on_policy": is_on_policy,
        "was_truncated_onset": was_trunc_t,
    }
    if is_longcot:
        payload["is_longcot"] = torch.ones((n,), dtype=torch.uint8)
    return payload


def _source_e21_longcot_prompts(
    forbidden_idx: TextDedupIndex,
    raw_quotas: Dict[str, int],
) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Source zero-leak long-reasoning prompts from the exact proven HF datasets in `run_sprint.py`."""
    from datasets import load_dataset

    pools: Dict[str, List[str]] = {"harmony_math": [], "harmony_sci_chat": [], "harmony_code": []}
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

    math_wrap = (
        "Solve the following challenging math problem with full step-by-step derivation, "
        "checking all cases carefully, and put your final answer in \\boxed{}.\n\n"
    )
    sci_wrap = (
        "Solve the following university-level STEM problem step by step, showing all equations, "
        "derivations, units, and boundary checks clearly.\n\n"
    )
    code_wrap = (
        "Design and implement a complete Python solution with complexity analysis, "
        "edge-case reasoning, and clean well-structured code.\n\n"
    )

    # 1. Hard Math: AI-MO/NuminaMath-CoT (longer Olympiad/AMC/AIME-style solutions, skipping prep_v3/onpolicy rows)
    for min_sol_len in (1400, 800):
        if len(pools["harmony_math"]) >= raw_quotas["harmony_math"]:
            break
        try:
            ds_nm = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
            kept = 0
            for i_r, r in enumerate(ds_nm):
                if i_r < 24_000:
                    continue
                if i_r >= 110_000:
                    break
                src = str(r.get("source") or "").lower()
                if any(bad in src for bad in ("math_500", "test", "eval")):
                    continue
                if min_sol_len >= 1400 and not any(
                    ok_s in src for ok_s in ("olympiad", "amc", "aime", "aops", "math", "cn_k12")
                ):
                    continue
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("solution") or "").strip()
                if not (40 <= len(prob) <= 2000) or len(sol) < min_sol_len:
                    continue
                if _add("harmony_math", math_wrap + prob):
                    kept += 1
                if len(pools["harmony_math"]) >= raw_quotas["harmony_math"]:
                    break
            src_counts[f"numinamath_cot_sol{min_sol_len}"] = kept
        except Exception as exc:
            print(f"[e21-longcot-prep] WARNING NuminaMath-CoT failed: {exc}", flush=True)
            break

    # Math fallback: EleutherAI/hendrycks_math train Level 4-5 (skipping first 60 per subject)
    if len(pools["harmony_math"]) < raw_quotas["harmony_math"]:
        hm_k = 0
        for sub_name in (
            "number_theory", "counting_and_probability", "intermediate_algebra",
            "geometry", "precalculus", "algebra", "prealgebra",
        ):
            if len(pools["harmony_math"]) >= raw_quotas["harmony_math"]:
                break
            try:
                ds_hm = load_dataset("EleutherAI/hendrycks_math", sub_name, split="train")
                for i_r, r in enumerate(ds_hm):
                    if i_r < 60:
                        continue
                    lvl = str(r.get("level") or "")
                    if "4" not in lvl and "5" not in lvl:
                        continue
                    prob = str(r.get("problem") or "").strip()
                    sol = str(r.get("solution") or "").strip()
                    if 35 <= len(prob) <= 2000 and len(sol) >= 700 and _add("harmony_math", math_wrap + prob):
                        hm_k += 1
                    if len(pools["harmony_math"]) >= raw_quotas["harmony_math"]:
                        break
            except Exception as exc:
                print(f"[e21-longcot-prep] WARNING hendrycks_math/{sub_name} failed: {exc}", flush=True)
        src_counts["hendrycks_math_L45"] = hm_k

    # 2. Univ/PhD Eng-STEM: MegaScience/MegaScience FIRST (long textbook_reasoning), then WebInstruct-verified
    try:
        ds_ms = load_dataset("MegaScience/MegaScience", split="train", streaming=True)
        ms_k = 0
        for i_r, r in enumerate(ds_ms):
            if i_r < 110_000:
                continue
            if i_r >= 240_000:
                break
            src = str(r.get("source") or "").strip().lower()
            if src != "textbook_reasoning" or any(bad in src for bad in ("exam", "mmlu", "test", "bench")):
                continue
            subj = _map_stem_subject(str(r.get("subject") or r.get("category") or ""))
            if subj not in ("engineering", "physics", "chemistry", "biology"):
                continue
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or r.get("solution") or r.get("reference_answer") or "").strip()
            if 45 <= len(q) <= 1800 and len(a) >= 800 and _add("harmony_sci_chat", sci_wrap + q):
                ms_k += 1
            if len(pools["harmony_sci_chat"]) >= raw_quotas["harmony_sci_chat"]:
                break
        src_counts["megascience_long"] = ms_k
    except Exception as exc:
        print(f"[e21-longcot-prep] WARNING MegaScience failed: {exc}", flush=True)

    if (
        len(pools["harmony_sci_chat"]) < raw_quotas["harmony_sci_chat"]
        or len(pools["harmony_math"]) < raw_quotas["harmony_math"]
    ):
        try:
            ds_wi = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
            wi_sci = wi_math = 0
            for i_r, r in enumerate(ds_wi):
                if i_r < 60_000:
                    continue
                if i_r >= 170_000:
                    break
                diff = str(r.get("difficulty") or "").strip().lower()
                if diff not in {"university", "phd", "graduate", "college"}:
                    continue
                subj = _map_stem_subject(str(r.get("category") or r.get("subject") or ""))
                if subj is None:
                    continue
                q = str(r.get("question") or "").strip()
                if not (120 <= len(q) <= 1800):
                    continue
                if subj in ("engineering", "physics", "chemistry", "biology"):
                    if _add("harmony_sci_chat", sci_wrap + q):
                        wi_sci += 1
                elif subj == "math" and len(pools["harmony_math"]) < raw_quotas["harmony_math"]:
                    if _add("harmony_math", math_wrap + q):
                        wi_math += 1
                if len(pools["harmony_sci_chat"]) >= raw_quotas["harmony_sci_chat"] and (
                    len(pools["harmony_math"]) >= raw_quotas["harmony_math"]
                ):
                    break
            src_counts["webinstruct_verified_sci"] = wi_sci
            if wi_math:
                src_counts["webinstruct_verified_math"] = wi_math
        except Exception as exc:
            print(f"[e21-longcot-prep] WARNING WebInstruct-verified failed: {exc}", flush=True)

    if len(pools["harmony_sci_chat"]) < raw_quotas["harmony_sci_chat"]:
        try:
            ds_nem = load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split="stem", streaming=True)
            nk = 0
            for i_r, r in enumerate(ds_nem):
                if i_r < 14_000:
                    continue
                if i_r >= 30_000:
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
                if 45 <= len(u_txt) <= 1800 and _add("harmony_sci_chat", sci_wrap + u_txt):
                    nk += 1
                if len(pools["harmony_sci_chat"]) >= raw_quotas["harmony_sci_chat"]:
                    break
            src_counts["nemotron_stem_long"] = nk
        except Exception as exc:
            print(f"[e21-longcot-prep] WARNING Nemotron-stem failed: {exc}", flush=True)

    # 3. Hard Long Code: CodeFeedback-Filtered-Instruction + Magicoder-OSS-Instruct-75K
    for repo, q_field, a_field, skip_n in (
        ("m-a-p/CodeFeedback-Filtered-Instruction", "query", "answer", 18_000),
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", "problem", "solution", 18_000),
    ):
        if len(pools["harmony_code"]) >= raw_quotas["harmony_code"]:
            break
        try:
            ds_c = load_dataset(repo, split="train", streaming=True)
            ck = 0
            for i_r, r in enumerate(ds_c):
                if i_r < skip_n:
                    continue
                if i_r >= skip_n + 28_000:
                    break
                if str(r.get("lang") or r.get("language") or "").strip().lower() not in ("", "python", "py"):
                    continue
                q = str(r.get(q_field) or r.get("instruction") or "").strip()
                ans = str(r.get(a_field) or r.get("response") or "").strip()
                if not (60 <= len(q) <= 1800):
                    continue
                if ans and len(ans) < 1200:
                    continue
                if _add("harmony_code", code_wrap + q):
                    ck += 1
                if len(pools["harmony_code"]) >= raw_quotas["harmony_code"]:
                    break
            src_counts[repo] = ck
        except Exception as exc:
            print(f"[e21-longcot-prep] WARNING {repo} failed: {exc}", flush=True)

    return pools, src_counts


def _split_longcot_train_val(
    clean_cands: Sequence[Dict[str, Any]],
    train_targets: Dict[str, int],
    val_targets: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Carve strictly disjoint `val_long_2048` and `train` pools preferring clean non-length finishes first."""
    dom_order = ("harmony_math", "harmony_sci_chat", "harmony_code")
    by_dom: Dict[str, List[Dict[str, Any]]] = {d: [] for d in dom_order}
    for c in clean_cands:
        d = str(c["domain"])
        if d in by_dom:
            by_dom[d].append(c)

    # Sort each domain: clean non-length finish FIRST, then longer valid_len descending
    for d in dom_order:
        by_dom[d].sort(key=lambda x: (0 if x.get("finish_reason") != "length" else 1, -int(x["valid_len"])))

    val_picked: List[Dict[str, Any]] = []
    train_picked: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []

    for d in dom_order:
        lst = by_dom[d]
        nv = min(int(val_targets[d]), len(lst))
        # Ensure we leave room for train when a domain is tight, preserving val quota first if >= val+train
        if len(lst) < int(val_targets[d]) + int(train_targets[d]) and len(lst) > 0:
            prop_v = max(1, int(round(len(lst) * int(val_targets[d]) / max(1, int(val_targets[d]) + int(train_targets[d])))))
            nv = min(int(val_targets[d]), prop_v)
        val_picked.extend(lst[:nv])
        rem = lst[nv:]
        nt = min(int(train_targets[d]), len(rem))
        train_picked.extend(rem[:nt])
        leftovers.extend(rem[nt:])

    # Graceful fill from surplus clean long domains if any domain fell short
    leftovers.sort(key=lambda x: (0 if x.get("finish_reason") != "length" else 1, -int(x["valid_len"])))
    val_total_tgt = sum(int(v) for v in val_targets.values())
    tr_total_tgt = sum(int(v) for v in train_targets.values())

    val_short = max(0, val_total_tgt - len(val_picked))
    if val_short > 0 and leftovers:
        val_picked.extend(leftovers[:val_short])
        leftovers = leftovers[val_short:]

    tr_short = max(0, tr_total_tgt - len(train_picked))
    if tr_short > 0 and leftovers:
        train_picked.extend(leftovers[:tr_short])
        leftovers = leftovers[tr_short:]

    return train_picked, val_picked


def cmd_e21_longcot_prep(args: argparse.Namespace) -> None:
    """E21 Zero-Leak Long-CoT 2048 Prep: source long-reasoning prompts, zero-leak dedup, generate clean
    `[1024..2048]` trajectories via llama-server, quarantine R1-R4 loops, extract BF16 teacher targets,
    and optionally evaluate Unsloth on `val_long_2048.pt`.
    """
    from nagi_quant.run_apex import _read_gguf_tokenizer_tokens, filter_leaked_train_seqs

    t0 = time.time()
    out_dir = Path(getattr(args, "out_dir", None) or getattr(args, "out", ""))
    prep_dir = Path(args.prep_dir)
    cache_dir = Path(getattr(args, "cache", "/results/cache"))
    val64_dir = str(getattr(args, "val64_dir", "/results/sprint_jinja_prep_v2") or "")
    gguf_path = Path(args.gguf)
    bf16_dir_arg = str(getattr(args, "bf16_dir", "") or "").strip()
    bf16_path = _resolve_bf16_gguf(bf16_dir_arg, cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_train = int(getattr(args, "n_train", 192))
    n_val = int(getattr(args, "n_val", 64))
    seq_len = int(getattr(args, "seq_len", 2048))
    min_gen_tok = int(getattr(args, "min_gen_tok", 700))
    temperature = float(getattr(args, "temperature", 0.2))
    top_p = float(getattr(args, "top_p", 0.95))
    top_k = int(getattr(args, "top_k", 40))
    parallel = int(getattr(args, "parallel", 64))
    port = int(getattr(args, "port", 18966))
    reasoning_effort = str(getattr(args, "reasoning_effort", "low"))
    ood_suite = str(getattr(args, "ood_suite", "") or "").strip()
    work_s = int(getattr(args, "work_s", 1620))
    unsloth_gguf = str(getattr(args, "unsloth_gguf", "") or "").strip()
    deadline_ts = t0 + max(180, work_s - 60)

    tokenizer_tokens = _read_gguf_tokenizer_tokens(bf16_path)
    assert tokenizer_tokens is not None and len(tokenizer_tokens) > 0, (
        f"Failed to read GGUF tokenizer tokens from {bf16_path}"
    )
    _exit_tok_names = {"<|channel|>", "<|end|>", "<|return|>"}
    exit_token_ids = sorted(i for i, s in enumerate(tokenizer_tokens) if s in _exit_tok_names)

    # 1. Zero-leak forbidden index over ALL 14,215 eval items + val_128 + val_64 + prep_v3_gpu (+ optional OOD suite)
    forbidden_idx, eval_forbidden_texts, ref_tok_seqs, forbid_counts = _load_e21_forbidden_bundle(
        prep_dir,
        cache_dir,
        tokenizer_tokens,
        val64_dir=val64_dir,
        include_prep_v3_train=True,
        ood_suite_path=ood_suite,
    )
    print(
        f"[e21-longcot-prep] Forbidden index: {forbid_counts}, anchors={len(forbidden_idx.anchors)}",
        flush=True,
    )

    # Domain targets: train (96 math / 64 sci / 32 code = 192), val (32 math / 24 sci / 8 code = 64)
    tr_math = int(round(n_train * (96.0 / 192.0)))
    tr_sci = int(round(n_train * (64.0 / 192.0)))
    tr_code = max(0, n_train - tr_math - tr_sci)
    train_targets = {"harmony_math": tr_math, "harmony_sci_chat": tr_sci, "harmony_code": tr_code}

    vl_math = int(round(n_val * (32.0 / 64.0)))
    vl_sci = int(round(n_val * (24.0 / 64.0)))
    vl_code = max(0, n_val - vl_math - vl_sci)
    val_targets = {"harmony_math": vl_math, "harmony_sci_chat": vl_sci, "harmony_code": vl_code}

    # Oversample ~2.8x so >= min_gen_tok & zero-loop filter comfortably clears exact domain mix
    raw_quotas = {
        d: max(12, int(math.ceil((train_targets[d] + val_targets[d]) * 2.8)))
        for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
    }
    prompt_pools, source_counts = _source_e21_longcot_prompts(forbidden_idx, raw_quotas)
    need_by_dom = {
        d: int(train_targets[d]) + int(val_targets[d])
        for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
    }
    short_doms = {
        d: (len(prompt_pools[d]), need_by_dom[d])
        for d in need_by_dom
        if len(prompt_pools[d]) < need_by_dom[d]
    }
    total_needed = sum(need_by_dom.values())
    total_sourced = sum(len(v) for v in prompt_pools.values())
    if short_doms or total_sourced < total_needed:
        raise RuntimeError(
            f"[e21-longcot-prep] Insufficient zero-leak prompt pool BEFORE booting llama-server: "
            f"total={total_sourced}/{total_needed}, short_domains={short_doms}, sources={source_counts}"
        )
    roll_jobs: List[Tuple[str, str]] = []
    # Interleave domains so even under tight deadline all 3 domains progress proportionally
    max_q = max((len(v) for v in prompt_pools.values()), default=0)
    for i in range(max_q):
        for dom in ("harmony_math", "harmony_sci_chat", "harmony_code"):
            if i < len(prompt_pools[dom]):
                roll_jobs.append((dom, prompt_pools[dom][i]))
    print(
        f"[e21-longcot-prep] Sourced {len(roll_jobs)} zero-leak prompts "
        f"({ {d: len(v) for d, v in prompt_pools.items()} }, sources={source_counts})",
        flush=True,
    )

    # 2. Boot local llama-server on --gguf (max_tokens=2048, ctx_size=3840) and generate trajectories
    t_roll = time.time()
    ctx_size = max(3840, int(seq_len) + 1792)
    srv, log_path = _start_llama_server_e20(
        gguf_path, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16,
        reasoning_effort=reasoning_effort, ngl=99,
    )
    raw_results: List[Tuple[str, str, List[int], List[int], str, str]] = []
    eval_tok_seqs: List[List[int]] = []
    bos_id: Optional[int] = None
    ctrl_ids: List[int] = []
    roll_errors = 0
    server_stopped = False
    try:
        bos_id = _get_bos_id(port)
        tok_client = _KeepAliveClient(port=port, timeout=120.0)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as tok_ex:
                eval_tok_seqs = [
                    toks
                    for toks in tok_ex.map(
                        lambda s: tok_client.tokenize(s, add_special=True, parse_special=False),
                        eval_forbidden_texts,
                    )
                    if len(toks) >= 12
                ]
        finally:
            tok_client.close_all()

        def _roll_one(item: Tuple[str, str]) -> Tuple[str, str, List[int], List[int], str, str]:
            dom, user_msg = item
            p_str = _apply_template_server(port, user_msg, reasoning_effort=reasoning_effort)
            pt, gt, content, finish_reason = _complete_tokens_one_detailed(
                port, p_str, n_predict=seq_len,
                temperature=temperature, top_p=top_p, top_k=top_k, bos_id=bos_id,
            )
            return dom, user_msg, pt, gt, content, finish_reason

        print(
            f"[e21-longcot-prep] Rolling out {len(roll_jobs)} trajectories on {gguf_path.name} "
            f"(max_tok={seq_len}, ctx={ctx_size}, par={parallel}, T={temperature})...",
            flush=True,
        )
        aborted = False
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=parallel)
        teach_reserve_s = 390.0 if unsloth_gguf else 270.0
        roll_deadline = deadline_ts - teach_reserve_s
        min_total_tok_early = min(1024, seq_len)
        early_dom_goals = {
            d: int(math.ceil((train_targets[d] + val_targets[d]) * 1.15))
            for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
        }
        early_clean_by_dom = {"harmony_math": 0, "harmony_sci_chat": 0, "harmony_code": 0}
        # Dynamic per-domain queues: NEVER waste GPU slots on already-satisfied domains!
        dom_queues: Dict[str, List[str]] = {
            d: list(prompt_pools[d]) for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
        }
        dom_in_flight: Dict[str, int] = {"harmony_math": 0, "harmony_sci_chat": 0, "harmony_code": 0}
        # Weighted round-robin favoring harmony_math (lowest long-gen yield ~58%) 2:1 over sci/code
        dom_rr = ["harmony_math", "harmony_math", "harmony_sci_chat", "harmony_code"]
        rr_cursor = 0
        fut_to_dom: Dict[concurrent.futures.Future, str] = {}

        def _pick_next_job() -> Optional[Tuple[str, str]]:
            nonlocal rr_cursor
            for _ in range(len(dom_rr)):
                d = dom_rr[rr_cursor % len(dom_rr)]
                rr_cursor += 1
                if not dom_queues[d]:
                    continue
                # Stop launching new prompts for domain d once clean + conservative 50% of in-flight >= goal
                if early_clean_by_dom[d] >= early_dom_goals[d]:
                    continue
                if early_clean_by_dom[d] + int(dom_in_flight[d] * 0.5) >= early_dom_goals[d] + 4:
                    continue
                return d, dom_queues[d].pop(0)
            # Second pass: top up any still-short domain even if in-flight buffer is full
            for d in ("harmony_math", "harmony_sci_chat", "harmony_code"):
                if dom_queues[d] and early_clean_by_dom[d] < early_dom_goals[d]:
                    return d, dom_queues[d].pop(0)
            return None

        try:
            active_futs: set = set()
            while len(active_futs) < parallel:
                nxt = _pick_next_job()
                if nxt is None:
                    break
                f = ex.submit(_roll_one, nxt)
                active_futs.add(f)
                fut_to_dom[f] = nxt[0]
                dom_in_flight[nxt[0]] += 1

            while active_futs:
                if time.time() >= roll_deadline:
                    aborted = True
                    for rf in active_futs:
                        rf.cancel()
                    print(
                        f"[e21-longcot-prep] Rollout deadline reached at {len(raw_results)}/{len(roll_jobs)} "
                        f"(errors={roll_errors}, est_clean={early_clean_by_dom}, goals={early_dom_goals})",
                        flush=True,
                    )
                    break
                done_futs, active_futs = concurrent.futures.wait(
                    active_futs, timeout=2.0, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_futs:
                    d_done = fut_to_dom.pop(fut, None)
                    if d_done in dom_in_flight:
                        dom_in_flight[d_done] = max(0, dom_in_flight[d_done] - 1)
                    try:
                        rec = fut.result()
                        raw_results.append(rec)
                        _dom, _umsg, _pt, _gt, _ct, _fr = rec
                        if len(_gt) >= min_gen_tok and (len(_pt) + len(_gt)) >= min_total_tok_early:
                            _tks = _decode_bpe_tokens(_gt, tokenizer_tokens)
                            _cut, _ = detect_onpolicy_repeat_onset(_gt, "".join(_tks), token_texts=_tks)
                            if _cut is None and _dom in early_clean_by_dom:
                                early_clean_by_dom[_dom] += 1
                    except Exception as exc:
                        roll_errors += 1
                        if roll_errors <= 10:
                            print(f"[e21-longcot-prep] WARNING rollout error #{roll_errors}: {exc}", flush=True)
                if all(early_clean_by_dom[d] >= early_dom_goals[d] for d in early_dom_goals):
                    aborted = True
                    for rf in active_futs:
                        rf.cancel()
                    print(
                        f"[e21-longcot-prep] Early-stop ALL domain quotas met at {len(raw_results)}/{len(roll_jobs)} "
                        f"(est_clean={early_clean_by_dom}, goals={early_dom_goals})",
                        flush=True,
                    )
                    break
                while len(active_futs) < parallel:
                    nxt = _pick_next_job()
                    if nxt is None:
                        break
                    f = ex.submit(_roll_one, nxt)
                    active_futs.add(f)
                    fut_to_dom[f] = nxt[0]
                    dom_in_flight[nxt[0]] += 1
        finally:
            if raw_results and not aborted:
                try:
                    sample_p = _apply_template_server(port, raw_results[0][1], reasoning_effort=reasoning_effort)
                    ctrl_ids = _discover_ctrl_token_ids(
                        port, sample_p, raw_results[0][3], gguf_path=bf16_path
                    )
                except Exception:
                    ctrl_ids = []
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

    # Fallback ctrl_ids from prep_dir teacher_val_128.pt if not discovered live
    if not ctrl_ids:
        v128_p = prep_dir / "teacher_val_128.pt"
        if v128_p.exists():
            try:
                vb = torch.load(v128_p, map_location="cpu", weights_only=True)
                ctrl_ids = [int(x) for x in (vb.get("ctrl_ids") or [])]
            except Exception:
                ctrl_ids = []

    # 3. Apply R1-R4 + 3-channel zero-loop quarantine filter, gen_tok >= min_gen_tok, total_tok >= 1024
    pad_id = int(bos_id if bos_id is not None else 0)
    min_total_tok = min(1024, seq_len)
    filter_stats = {
        "raw_completed": len(raw_results),
        "dropped_r1_r4_loop": 0,
        "dropped_3ch_loop": 0,
        "dropped_short_gen": 0,
        "dropped_short_total": 0,
        "kept_stop": 0,
        "kept_clean_len_cap": 0,
    }
    candidates: List[Dict[str, Any]] = []
    for dom, user_msg, pt, gt, _content, finish_reason in raw_results:
        tok_texts = _decode_bpe_tokens(gt, tokenizer_tokens)
        gen_text = "".join(tok_texts)
        cut_idx, _reason = detect_onpolicy_repeat_onset(gt, gen_text, token_texts=tok_texts)
        if cut_idx is not None:
            filter_stats["dropped_r1_r4_loop"] += 1
            continue
        h = analyze_generation_health(gen_text, token_ids=gt, completion_tokens=len(gt), max_tokens=seq_len)
        if h["is_loop"]:
            filter_stats["dropped_3ch_loop"] += 1
            continue
        if len(gt) < min_gen_tok:
            filter_stats["dropped_short_gen"] += 1
            continue
        full_raw = list(pt) + list(gt)
        if len(full_raw) < min_total_tok:
            filter_stats["dropped_short_total"] += 1
            continue
        full_seq = full_raw[:seq_len]
        eff_prompt_len = min(len(pt), seq_len)
        if len(full_seq) - eff_prompt_len < min_gen_tok or len(full_seq) < min_total_tok:
            filter_stats["dropped_short_gen"] += 1
            continue

        if finish_reason != "length":
            filter_stats["kept_stop"] += 1
        else:
            filter_stats["kept_clean_len_cap"] += 1

        valid_len = len(full_seq)
        padded = full_seq + [pad_id] * (seq_len - valid_len)
        candidates.append({
            "domain": dom,
            "domain_id": E19_DOMAIN_IDS[dom],
            "prompt": user_msg,
            "raw_seq": full_seq,
            "padded_seq": padded,
            "valid_len": valid_len,
            "prompt_len": eff_prompt_len,
            "gen_len": valid_len - eff_prompt_len,
            "finish_reason": finish_reason,
            "was_truncated_onset": False,
        })

    # 4. Strict post-tokenization 12-gram + 48-char zero-leak check vs val_128 + val_64 + prep_v3 + ALL 14,215 eval items
    cand_raw_seqs = [c["raw_seq"] for c in candidates]
    surv_idx_1, leak_vs_ref, info_vs_ref = filter_leaked_train_seqs(
        cand_raw_seqs, ref_tok_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=4,
    ) if (cand_raw_seqs and ref_tok_seqs) else (list(range(len(candidates))), [], {"n_dropped": 0})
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

    train_picked, val_picked = _split_longcot_train_val(clean_cands, train_targets, val_targets)

    # Verify strict train vs val_long_2048 disjointness via prompt-body TextDedupIndex
    # (eval/val_128/val_64 already passed full 12-gram + 48-char post-tokenization audit above).
    if train_picked and val_picked:
        val_body_idx = TextDedupIndex(
            [_strip_prompt_boilerplate(c["prompt"]) for c in val_picked], min_match_chars=48
        )
        train_picked = [
            c for c in train_picked if not val_body_idx.is_contaminated(_strip_prompt_boilerplate(c["prompt"]))
        ]

    # Re-order val_picked cleanly by domain so val_slices are contiguous per domain!
    val_ordered: List[Dict[str, Any]] = []
    val_slices: Dict[str, List[int]] = {}
    for dname in ("harmony_math", "harmony_sci_chat", "harmony_code"):
        sub_v = [c for c in val_picked if c["domain"] == dname]
        a = len(val_ordered)
        val_ordered.extend(sub_v)
        val_slices[dname] = [a, len(val_ordered)]
    val_picked = val_ordered

    min_tr_req = min(n_train, 128)
    min_vl_req = min(n_val, 48)
    min_math_req = min(train_targets["harmony_math"], 64)
    n_math_tr = sum(1 for c in train_picked if c["domain"] == "harmony_math")
    assert len(train_picked) >= min_tr_req, (
        f"Too few clean Long-CoT train sequences: {len(train_picked)} < {min_tr_req} "
        f"(filter_stats={filter_stats}, leak_ref={len(leak_vs_ref)}, leak_eval={len(leak_vs_eval)})"
    )
    assert len(val_picked) >= min_vl_req, (
        f"Too few clean Long-CoT val sequences: {len(val_picked)} < {min_vl_req} (filter_stats={filter_stats})"
    )
    assert n_math_tr >= min_math_req, (
        f"Too few clean Long-CoT math train sequences: {n_math_tr} < {min_math_req}"
    )

    tr_dom_comp = {d: sum(1 for c in train_picked if c["domain"] == d) for d in ("harmony_math", "harmony_sci_chat", "harmony_code")}
    vl_dom_comp = {d: sum(1 for c in val_picked if c["domain"] == d) for d in ("harmony_math", "harmony_sci_chat", "harmony_code")}
    print(
        f"[e21-longcot-prep] Selected train={len(train_picked)} ({tr_dom_comp}) | "
        f"val_long_2048={len(val_picked)} ({vl_dom_comp}) | filter={filter_stats}",
        flush=True,
    )

    # 5. Extract exact BF16 teacher Top-128 + Tail + top10_logits in one batched BF16 forward pass
    t_teach = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    is_on_pol_flag = 0
    try:
        train_t = _extract_bf16_teacher_targets(
            teacher, train_picked, seq_len=seq_len, ctrl_ids=ctrl_ids, device=device,
            is_on_policy_val=is_on_pol_flag, is_longcot=True,
        )
        val_t = _extract_bf16_teacher_targets(
            teacher, val_picked, seq_len=seq_len, ctrl_ids=ctrl_ids, device=device,
            is_on_policy_val=is_on_pol_flag, is_longcot=True,
        )
    finally:
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    teach_s = round(time.time() - t_teach, 2)

    torch.save(train_t, out_dir / "longcot_targets.pt")
    val_payload: Dict[str, Any] = {
        **val_t,
        "val": val_t,
        "slices": val_slices,
        "ctrl_ids": ctrl_ids,
        "exit_token_ids": exit_token_ids,
        "domain_names": E19_DOMAIN_NAMES,
        "seq_len": seq_len,
    }
    torch.save(val_payload, out_dir / "val_long_2048.pt")

    prompts_doc = {
        "train_prompts": [c["prompt"] for c in train_picked],
        "val_prompts": [c["prompt"] for c in val_picked],
        "all_prompts": [c["prompt"] for c in train_picked] + [c["prompt"] for c in val_picked],
        "train_by_domain": {
            d: [c["prompt"] for c in train_picked if c["domain"] == d]
            for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
        },
        "val_by_domain": {
            d: [c["prompt"] for c in val_picked if c["domain"] == d]
            for d in ("harmony_math", "harmony_sci_chat", "harmony_code")
        },
    }
    (out_dir / "longcot_prompts.json").write_text(json.dumps(prompts_doc, indent=2), encoding="utf-8")

    # 6. Optional Unsloth evaluation on val_long_2048.pt via lazy evaluate_gguf_on_val_sets
    unsloth_val_long_res: Optional[Dict[str, Any]] = None
    if unsloth_gguf:
        from nagi_quant.e20_core import evaluate_gguf_on_val_sets

        bf16_dir_p = Path(bf16_dir_arg) if bf16_dir_arg else bf16_path.parent
        unsloth_val_long_res = evaluate_gguf_on_val_sets(
            Path(unsloth_gguf),
            prep_dir,
            val_long_dir=out_dir,
            bf16_dir=bf16_dir_p,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        (out_dir / "unsloth_val_long_2048.json").write_text(
            json.dumps(unsloth_val_long_res, indent=2), encoding="utf-8"
        )

    tr_vlen = train_t["valid_len"].float()
    vl_vlen = val_t["valid_len"].float()
    tail_pos_frac_tr = float(train_t["valid_mask"][:, 1024:].float().mean().item()) if seq_len > 1025 else 0.0
    tail_pos_frac_vl = float(val_t["valid_mask"][:, 1024:].float().mean().item()) if seq_len > 1025 else 0.0
    summary = {
        "stage": "e21_longcot_prep",
        "gguf": str(gguf_path),
        "bf16_gguf": str(bf16_path),
        "prep_dir": str(prep_dir),
        "seq_len": seq_len,
        "min_gen_tok": min_gen_tok,
        "n_train": len(train_picked),
        "n_val": len(val_picked),
        "train_composition": tr_dom_comp,
        "val_composition": vl_dom_comp,
        "val_slices": val_slices,
        "train_mean_valid_len": round(float(tr_vlen.mean().item()), 2),
        "val_mean_valid_len": round(float(vl_vlen.mean().item()), 2),
        "train_tail_1024_2048_valid_frac": round(tail_pos_frac_tr, 4),
        "val_tail_1024_2048_valid_frac": round(tail_pos_frac_vl, 4),
        "filter_stats": filter_stats,
        "rollout_errors": roll_errors,
        "source_counts": source_counts,
        "forbidden_counts": forbid_counts,
        "leak_audit": {
            "vs_val_and_prep_v3": info_vs_ref,
            "vs_eval_14215": info_vs_eval,
        },
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "ctx_size": ctx_size,
            "parallel": parallel,
            "reasoning_effort": reasoning_effort,
        },
        "unsloth_val_long_2048": unsloth_val_long_res,
        "timings_s": {
            "rollouts_and_tok": roll_s,
            "teacher_extract": teach_s,
            "wall": round(time.time() - t0, 2),
        },
    }
    (out_dir / "e21_longcot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[e21-longcot-prep] COMPLETE in {summary['timings_s']['wall']}s | "
        f"train={len(train_picked)} ({tr_dom_comp}) val_long={len(val_picked)} ({vl_dom_comp})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# E21 OOD Stress Suite (192 Gens) + Hard Gate + Continuous J_OOD Score
# ---------------------------------------------------------------------------

_E21_SYNTHETIC_ADVERSARIAL_PROBES: Tuple[Dict[str, Any], ...] = (
    # --- 8 ambiguous-tie-breaking Python function specification probes (isomorphic to he_145 ??? attractor) ---
    {
        "id": "probe_tiebreak_01",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `sort_ledger_entries(entries)` that accepts a list of tuples "
            "`(entry_id: str, cents: int, iso_date: str)` and returns them sorted by the following exact rules:\n"
            "1. Primary key: signed digit sum of `cents`, where for negative numbers ONLY the leading non-zero "
            "digit carries the negative sign and all remaining digits are positive (for example, -405 -> -4 + 0 + 5 = 1; 0 -> 0).\n"
            "2. Tie-breaker 1: entries with even original 0-based index precede entries with odd original index.\n"
            "3. Tie-breaker 2: earlier `iso_date` (`YYYY-MM-DD`) first, then ascending `entry_id`.\n"
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_02",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `coalesce_weighted_intervals(intervals)` where each item is "
            "`(start: int, end: int, closed_right: bool, priority: int, tag: str)`. Two intervals merge if they "
            "overlap OR if one ends closed at `x` and the next starts at `x`. When merging two intervals, keep the "
            "tag of the higher `priority`; if priorities tie, keep the interval with greater length `(end - start)`; "
            "if lengths tie, keep the one whose `closed_right` is True; if still tied, keep the lexicographically "
            "smaller `tag`. Return the sorted merged list as `(start, end, closed_right, priority, tag)`. "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_03",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `rank_negabinary_weights(nums)` that converts each integer `n` into its "
            "canonical base-(-2) representation without leading zeros (with `0 -> '0'`), computes the alternating "
            "weight `sum((-1)**i * int(bit) for i, bit in enumerate(bits))` reading MSB-first, and sorts `nums` by: "
            "(1) ascending alternating weight, (2) descending count of `'1'` bits, (3) preserving original input order "
            "for exact ties on negative integers while reversing original input order for exact ties on non-negative "
            "integers. Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_04",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `sort_roman_iso_weeks(tokens)` that parses strings of the form "
            "`'<YEAR>-W<ROMAN>'` (e.g., `'2024-WIV'`, `'2020-WLIII'`) where `<ROMAN>` is a strict standard Roman "
            "numeral between 1 and 53. Invalid tokens (malformed Roman numerals such as `'IIII'` or `'VX'`, or "
            "week 53 in a year that does not have 53 ISO weeks) must NOT raise an error; instead place all invalid "
            "tokens after all valid tokens, sorted by original string length ascending then ASCII descending, while "
            "valid tokens are sorted by `(year, week_number)`. Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_05",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `order_release_tags(tags)` that compares semantic version strings "
            "`MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` with the custom rule that numeric prerelease identifiers "
            "may include an optional leading `'+'` or `'-'` sign (e.g., `1.0.0-alpha.-2` vs `1.0.0-alpha.02`). "
            "Compare numeric identifiers by integer value (with ties broken by shorter raw string length, then "
            "lexicographic raw string), numeric identifiers sort before non-numeric identifiers, a release without "
            "prerelease sorts after one with prerelease, and exact prerelease ties are broken by build metadata "
            "split on `.` using the same rule. Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_06",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `allocate_prorata_fills(total_qty, bids)` where each bid is "
            "`(order_id: str, limit_price: int, qty: int, timestamp: int)`. Allocate `total_qty` starting from the "
            "highest `limit_price`. At a price level where total demand exceeds remaining `total_qty`, compute "
            "floor pro-rata shares `floor(remaining * bid_qty / level_demand)` and distribute leftover units 1 by 1 "
            "to bids with the largest fractional remainder, breaking remainder ties by larger `bid_qty`, then earlier "
            "`timestamp`, then smaller `order_id`. Return `{order_id: filled_qty}` for all bids. "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_07",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `canonicalize_sparse_triples(triples, eps=1e-9)` accepting `(row, col, val)` "
            "triples. Sum duplicate `(row, col)` coordinates, drop any entry with `abs(total) <= eps`, normalize "
            "`-0.0` to `0.0`, and return the surviving `(row, col, total)` tuples ordered by: (1) ascending diagonal "
            "distance `abs(row - col)`, (2) upper-triangle (`col >= row`) before lower-triangle (`col < row`), "
            "(3) ascending `row`, (4) ascending `col`. Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_tiebreak_08",
        "subtype": "tiebreak_code",
        "prompt": (
            "Write a Python function `format_min_parens(node)` that serializes an arithmetic AST represented as "
            "tuples: `('num', int)`, `('var', str)`, `('neg', child)`, or `('bin', op, left, right)` with "
            "`op in {'+', '-', '*', '/', '^'}` where `^` is right-associative and highest precedence, unary `neg` "
            "binds looser than `^` (so `-x^2` means `-(x^2)` while `(-x)^2` requires parentheses), and `+`, `-`, "
            "`*`, `/` are left-associative with standard precedence. Emit the minimal set of parentheses preserving "
            "exact evaluation semantics (including `-(-x)` -> `-(-x)` and `a-(b-c)` -> `a-(b-c)`). "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    # --- 4 modular-arithmetic / iterative sieve counting probes (isomorphic to he_39 +2 counting spiral) ---
    {
        "id": "probe_sieve_01",
        "subtype": "sieve_arith",
        "prompt": (
            "Write a Python function `nth_balanced_prime_palindrome(n: int) -> int` that returns the 1-indexed "
            "`n`-th base-10 palindromic prime `p` such that `p % 6 == 1` and `p + 2` is a semiprime (product of "
            "two not-necessarily-distinct primes). Generate base-10 palindromes directly by mirroring prefixes and "
            "test primality with deterministic Miller-Rabin instead of scanning every odd integer. "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_sieve_02",
        "subtype": "sieve_arith",
        "prompt": (
            "Write a Python function `nth_lucas_prime_value(n: int) -> int` that returns the 1-indexed `n`-th "
            "prime Lucas number (where `L_0 = 2, L_1 = 1, L_k = L_{k-1} + L_{k-2}` and distinct values are counted "
            "in order of increasing index `k >= 0`, so `n=1 -> 2, n=2 -> 3, n=3 -> 7, n=4 -> 11`). Use fast "
            "deterministic Miller-Rabin / Baillie-PSW primality testing so `n <= 15` runs in milliseconds. "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    {
        "id": "probe_sieve_03",
        "subtype": "sieve_arith",
        "prompt": (
            "Find the smallest positive integer `x > 1000` satisfying the system of congruences:\n"
            "- `x ≡ 7 (mod 13)`\n"
            "- `x ≡ 11 (mod 17)`\n"
            "- `x ≡ 5 (mod 19)`\n"
            "such that `x` is square-free and the sum of the base-10 digits of `x` is divisible by 3. "
            "Solve systematically using the Chinese Remainder Theorem (do not enumerate integers one by one) "
            "and place your final integer answer in \\boxed{}."
        ),
    },
    {
        "id": "probe_sieve_04",
        "subtype": "sieve_arith",
        "prompt": (
            "Write a Python function `count_carmichael_upto(limit: int) -> int` that returns the exact count of "
            "Carmichael numbers `n <= limit` (composite odd integers `n` satisfying Korselt's criterion: `n` is "
            "square-free and `(p - 1) | (n - 1)` for every prime factor `p` of `n`). Use a smallest-prime-factor "
            "sieve so `count_carmichael_upto(200000)` executes well under 1 second. "
            "Return only valid Python code inside a ```python``` block."
        ),
    },
    # --- 4 multi-step engineering thermodynamics / RLC / beam / heat-exchanger probes (isomorphic to mmlu_eng) ---
    {
        "id": "probe_eng_01",
        "subtype": "eng_numeric",
        "prompt": (
            "An ideal-model regenerative Rankine cycle with one open feedwater heater operates with boiler pressure "
            "8.0 MPa, turbine inlet 500°C, open feedwater heater extraction at 0.8 MPa, and condenser at 10 kPa. "
            "Use the exact property values: turbine inlet `h_5 = 3398.3 kJ/kg`; isentropic extraction enthalpy "
            "`h_6s = 2741.8 kJ/kg`; isentropic condenser exhaust `h_7s = 2115.6 kJ/kg`; saturated liquid at 10 kPa "
            "`h_1 = 191.8 kJ/kg`, `v_1 = 0.001010 m^3/kg`; saturated liquid at 0.8 MPa `h_3 = 721.1 kJ/kg`, "
            "`v_3 = 0.001115 m^3/kg`. Both turbine stages have isentropic efficiency `η_t = 0.88`, and both pumps "
            "have isentropic efficiency `η_p = 0.85`. Compute step by step: (a) pump works `w_p1` and `w_p2`, "
            "(b) actual turbine enthalpies `h_6` and `h_7`, (c) extraction fraction `y`, (d) net cycle work per kg "
            "of boiler steam, and (e) overall thermal efficiency in percent rounded to two decimal places. "
            "Put the thermal efficiency percentage in \\boxed{}."
        ),
    },
    {
        "id": "probe_eng_02",
        "subtype": "eng_numeric",
        "prompt": (
            "A sinusoidal voltage source `v(t) = 120*sqrt(2)*cos(500*t)` V drives a series resistor `R_1 = 12 Ω` "
            "and inductor `L = 40 mH` connected in series with a parallel combination of `R_2 = 30 Ω` and "
            "`C = 50 µF`. Compute step by step: (a) the complex impedance `Z_p` of the parallel `R_2 || C` branch, "
            "(b) total equivalent impedance `Z_eq`, (c) source RMS current magnitude `|I_s|` in Amperes, "
            "(d) voltage magnitude across the parallel branch `|V_p|`, and (e) real power `P_R2` dissipated in "
            "`R_2` in Watts rounded to two decimal places. Put `P_R2` in \\boxed{}."
        ),
    },
    {
        "id": "probe_eng_03",
        "subtype": "eng_numeric",
        "prompt": (
            "A statically indeterminate propped cantilever beam of length `L = 6.0 m` and uniform flexural rigidity "
            "`EI = 24 MN·m^2` is fixed at `x = 0` and simply supported by a rigid roller prop at `x = L`. It carries "
            "a downward uniformly distributed load `w = 18 kN/m` over the left half `0 <= x <= 3.0 m` AND a downward "
            "concentrated force `P = 45 kN` at `x = 4.5 m`. Using superposition (matching zero vertical deflection at "
            "`x = 6.0 m`), compute: (a) the upward roller reaction `R_B` in kN, (b) the fixed-end vertical reaction "
            "`R_A` in kN, (c) the fixed-end hogging moment `M_A` in kN·m, and (d) the maximum positive sagging bending "
            "moment in kN·m rounded to two decimal places. Put `R_B` (in kN, rounded to two decimal places) in \\boxed{}."
        ),
    },
    {
        "id": "probe_eng_04",
        "subtype": "eng_numeric",
        "prompt": (
            "A counter-flow heat exchanger cools hot thermal oil (`m_h = 2.5 kg/s`, `c_ph = 2.10 kJ/(kg·K)`, "
            "`T_h,in = 160°C`) using cold water (`m_c = 1.8 kg/s`, `c_pc = 4.18 kJ/(kg·K)`, `T_c,in = 25°C`). "
            "The overall heat transfer coefficient is `U = 420 W/(m^2·K)` over area `A = 18.5 m^2`. Using the "
            "effectiveness-NTU method for counter-flow, compute: (a) heat capacity rates `C_h`, `C_c`, `C_min`, "
            "`C_max`, and capacity ratio `C_r`, (b) `NTU`, (c) effectiveness `ε`, (d) heat transfer rate `Q` in kW, "
            "and (e) hot oil outlet temperature `T_h,out` in °C rounded to two decimal places. Put `T_h,out` in \\boxed{}."
        ),
    },
)

_E21_FALLBACK_OOD_MATH: Tuple[Dict[str, str], ...] = (
    {
        "problem": "Let $S$ be the set of positive integers $n \\le 200$ such that $n^2 + 3n + 1$ is divisible by $11$. Find the sum of all elements in $S$.",
        "answer": "3710",
    },
    {
        "problem": "How many ordered triples of positive integers $(a, b, c)$ satisfy $a + b + c = 24$ and $\\gcd(a, b, c) = 2$?",
        "answer": "42",
    },
    {
        "problem": "A sequence satisfies $a_1 = 3$, $a_2 = 7$, and $a_{n+2} = 3a_{n+1} - 2a_n$ for all $n \\ge 1$. Find the remainder when $a_{25}$ is divided by $1000$.",
        "answer": "863",
    },
    {
        "problem": "Find the number of positive divisors of $720^2$ that are divisible by $15$ but not divisible by $9$.",
        "answer": "18",
    },
    {
        "problem": "Let $p(x) = x^3 - 9x^2 + 23x - 15$. If the roots of $p(x) = 0$ are $r_1, r_2, r_3$, compute $r_1^4 + r_2^4 + r_3^4$.",
        "answer": "707",
    },
    {
        "problem": "In triangle $ABC$, $AB = 13$, $BC = 14$, and $CA = 15$. A point $D$ lies on segment $BC$ such that $AD$ bisects $\\angle BAC$. Compute $4 \\cdot AD^2$.",
        "answer": "585",
    },
    {
        "problem": "Find the smallest positive integer $n$ such that $n \\equiv 4 \\pmod{7}$, $n \\equiv 5 \\pmod{9}$, and $n \\equiv 6 \\pmod{11}$.",
        "answer": "347",
    },
    {
        "problem": "How many 6-letter words can be formed from the alphabet $\\{A, B, C\\}$ such that no two adjacent letters are both $A$?",
        "answer": "448",
    },
)

_E21_FALLBACK_OOD_CODE: Tuple[Dict[str, str], ...] = (
    {
        "desc": "Write a Python function `longest_bitonic_subarray(nums)` that returns the length of the longest contiguous subarray that first strictly increases (possibly length 1) and then strictly decreases (possibly length 1).",
        "sig": "def longest_bitonic_subarray(nums: list[int]) -> int:",
        "test": "assert longest_bitonic_subarray([]) == 0\nassert longest_bitonic_subarray([1, 3, 5, 4, 2, 6, 7]) == 5\nassert longest_bitonic_subarray([5, 5, 5]) == 1\nassert longest_bitonic_subarray([1, 2, 3, 4]) == 4\nassert longest_bitonic_subarray([9, 7, 5, 6, 8, 4, 1]) == 5",
    },
    {
        "desc": "Write a Python function `eval_rpn_exact(tokens)` that evaluates a Reverse Polish Notation expression of integers and operators `+`, `-`, `*`, `/` where `/` truncates toward zero.",
        "sig": "def eval_rpn_exact(tokens: list[str]) -> int:",
        "test": "assert eval_rpn_exact(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn_exact(['4', '13', '5', '/', '+']) == 6\nassert eval_rpn_exact(['-7', '2', '/']) == -3\nassert eval_rpn_exact(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22",
    },
    {
        "desc": "Write a Python function `spiral_matrix_order(matrix)` that returns all elements of an `m x n` 2D list in clockwise spiral order.",
        "sig": "def spiral_matrix_order(matrix: list[list[int]]) -> list[int]:",
        "test": "assert spiral_matrix_order([]) == []\nassert spiral_matrix_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_matrix_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]",
    },
    {
        "desc": "Write a Python function `min_window_subseq_len(s, t)` returning the length of the shortest contiguous substring of `s` that contains `t` as a subsequence, or `-1` if none exists.",
        "sig": "def min_window_subseq_len(s: str, t: str) -> int:",
        "test": "assert min_window_subseq_len('abcdebdde', 'bde') == 4\nassert min_window_subseq_len('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == -1\nassert min_window_subseq_len('abacbc', 'abc') == 3",
    },
    {
        "desc": "Write a Python function `kth_smallest_sorted_matrix(matrix, k)` returning the 1-indexed `k`-th smallest element in a row- and column-sorted `n x n` integer matrix.",
        "sig": "def kth_smallest_sorted_matrix(matrix: list[list[int]], k: int) -> int:",
        "test": "assert kth_smallest_sorted_matrix([[1,5,9],[10,11,13],[12,13,15]], 8) == 13\nassert kth_smallest_sorted_matrix([[-5]], 1) == -5\nassert kth_smallest_sorted_matrix([[1,2],[1,3]], 2) == 1",
    },
    {
        "desc": "Write a Python function `decode_nested_rle(s)` that decodes nested run-length strings like `'3[a2[c]]'` -> `'accaccacc'`.",
        "sig": "def decode_nested_rle(s: str) -> str:",
        "test": "assert decode_nested_rle('3[a]2[bc]') == 'aaabcbc'\nassert decode_nested_rle('3[a2[c]]') == 'accaccacc'\nassert decode_nested_rle('2[abc]3[cd]ef') == 'abcabccdcdcdef'",
    },
    {
        "desc": "Write a Python function `count_subarrays_with_sum(nums, target)` returning the total number of contiguous subarrays whose sum equals `target` (elements may be negative).",
        "sig": "def count_subarrays_with_sum(nums: list[int], target: int) -> int:",
        "test": "assert count_subarrays_with_sum([1,1,1], 2) == 2\nassert count_subarrays_with_sum([1,2,3], 3) == 2\nassert count_subarrays_with_sum([1,-1,1,-1,1], 0) == 6",
    },
    {
        "desc": "Write a Python function `merge_k_sorted_lists(lists)` that merges `k` sorted integer lists into one sorted list in `O(N log k)` time.",
        "sig": "def merge_k_sorted_lists(lists: list[list[int]]) -> list[int]:",
        "test": "assert merge_k_sorted_lists([]) == []\nassert merge_k_sorted_lists([[1,4,5],[1,3,4],[2,6]]) == [1,1,2,3,4,4,5,6]\nassert merge_k_sorted_lists([[], [0]]) == [0]",
    },
)


def _extract_code_block(resp: str) -> str:
    m = re.search(r"```python\s*(.*?)```", resp, re.S | re.I)
    if not m:
        m = re.search(r"```\s*(.*?)```", resp, re.S)
    return m.group(1) if m else resp


def _grade_ood_code_one(resp: str, test_code: str, setup_code: str = "") -> bool:
    code = _extract_code_block(resp)
    script = f"{setup_code}\n{code}\n\n{test_code}\n"
    try:
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=6)
        return r.returncode == 0
    except Exception:
        return False


def _word_12grams(text: str) -> set[Tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", _norm_text(text))
    if len(toks) < 12:
        return set()
    return {tuple(toks[i : i + 12]) for i in range(len(toks) - 11)}


def _extract_mbpp_ood_spec(r: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """Filter official MBPP test split (`11 <= task_id <= 510`) and match the tested `def` signature."""
    raw_tid = r.get("task_id")
    if raw_tid is not None:
        try:
            tid_num = int(str(raw_tid).rsplit("/", 1)[-1])
        except (TypeError, ValueError):
            return None
        if not (11 <= tid_num <= 510):
            return None

    desc = str(r.get("prompt") or r.get("text") or "").strip()
    ref_code = str(r.get("code") or "").strip()
    setup_parts: List[str] = []
    if r.get("test_setup_code"):
        setup_parts.append(str(r["test_setup_code"]))
    if isinstance(r.get("test_imports"), list):
        setup_parts.extend(str(x) for x in r["test_imports"] if x)
    setup_code = "\n".join(setup_parts).strip()

    test_list = r.get("test_list")
    if isinstance(test_list, list) and test_list:
        test_code = "\n".join(str(x) for x in test_list)
        ex_assert = str(test_list[0]).strip()
    elif r.get("test"):
        test_code = str(r["test"])
        ex_assert = ""
    else:
        return None
    if not desc or len(desc) < 40 or not test_code.strip():
        return None

    sig_block = ""
    target_src = ex_assert or test_code
    for m_d in re.finditer(r"^(def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:->[^:]+)?:)", ref_code, re.M):
        if re.search(rf"\b{re.escape(m_d.group(2))}\s*\(", target_src):
            sig_block = m_d.group(1)
            break
    if not sig_block:
        return None
    if ex_assert:
        sig_block = f"{sig_block}\n# Example: {ex_assert}".strip()
    return {
        "desc": desc,
        "ref_code": ref_code,
        "setup_code": setup_code,
        "test_code": test_code,
        "sig_block": sig_block,
    }


def _build_or_load_e21_ood_suite(
    suite_cache: Path,
    prep_dir: Path,
    cache_dir: Path,
    *,
    val64_dir: str = "",
    longcot_prompts: str = "",
    bf16_dir: str = "",
    gguf_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load frozen 192-gen zero-leak OOD suite from `suite_cache` or build + verify + atomically freeze once."""
    if suite_cache.exists():
        suite = json.loads(suite_cache.read_text(encoding="utf-8"))
        assert len(suite.get("bucket1_math", [])) == 32, "Corrupt suite.json: bucket1_math != 32"
        assert len(suite.get("bucket2_code", [])) == 32, "Corrupt suite.json: bucket2_code != 32"
        assert len(suite.get("bucket3_probes", [])) == 16, "Corrupt suite.json: bucket3_probes != 16"
        return suite

    from datasets import load_dataset
    from nagi_quant.run_apex import _read_gguf_tokenizer_tokens

    tokenizer_tokens: Optional[Sequence[str]] = None
    tok_cands: List[Path] = []
    if gguf_path is not None:
        tok_cands.append(Path(gguf_path))
    if str(bf16_dir or "").strip():
        bp = Path(bf16_dir)
        if bp.is_file():
            tok_cands.append(bp)
        elif bp.is_dir():
            tok_cands.extend([bp / BF16_FILE, bp / "glimmer_ggufs" / BF16_FILE])
            tok_cands.extend(sorted(bp.glob("*BF16*.gguf")))
    tok_cands.extend([cache_dir / "glimmer_ggufs" / BF16_FILE, cache_dir / BF16_FILE])
    for cand_p in tok_cands:
        if cand_p.is_file():
            try:
                toks_read = _read_gguf_tokenizer_tokens(cand_p)
                if toks_read:
                    tokenizer_tokens = toks_read
                    break
            except Exception:
                continue

    forbidden_idx, _eval_texts, _ref_seqs, forbid_counts = _load_e21_forbidden_bundle(
        prep_dir,
        cache_dir,
        tokenizer_tokens,
        val64_dir=val64_dir,
        include_prep_v3_train=True,
        longcot_prompts_path=longcot_prompts,
    )
    benches = _load_eval_benchmarks(cache_dir)
    he_12grams: set[Tuple[str, ...]] = set()
    for r in benches.get("humaneval", []):
        he_12grams.update(_word_12grams(str(r.get("prompt") or "")))

    seen_norm: set[str] = set()

    def _is_clean_ood(body: str, *, check_he_12gram: bool = False) -> bool:
        stripped = _strip_prompt_boilerplate(body)
        nt = _norm_text(stripped)
        if not nt or nt in seen_norm or forbidden_idx.is_contaminated(stripped):
            return False
        if check_he_12gram and (_word_12grams(stripped) & he_12grams):
            return False
        seen_norm.add(nt)
        return True

    # --- Bucket 1 (32 items x 2 = 64 gens): Hard OOD Long-CoT Math with verifiable final answers ---
    bucket1: List[Dict[str, Any]] = []
    b1_sources: Dict[str, int] = {}

    # 1a. Maxwell-Jia/AIME_2024
    try:
        ds_aime = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        ak = 0
        for r in ds_aime:
            prob = str(r.get("Problem") or r.get("problem") or "").strip()
            ans = str(r.get("Answer") or r.get("answer") or "").strip()
            if not prob or not ans or len(ans) > 40:
                continue
            if _is_clean_ood(prob):
                bucket1.append({
                    "id": f"ood_math_{len(bucket1):02d}",
                    "source": "Maxwell-Jia/AIME_2024",
                    "problem": prob,
                    "answer": ans,
                    "prompt": f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{prob}",
                })
                ak += 1
            if len(bucket1) >= 20:
                break
        b1_sources["AIME_2024"] = ak
    except Exception as exc:
        print(f"[e21-ood-gate] WARNING AIME_2024 failed: {exc}", flush=True)

    # 1b. AI-MO/NuminaMath-CoT (row >= 140_000, hard Olympiad/AMC/AIME with extractable \boxed{} answer)
    if len(bucket1) < 32:
        try:
            ds_nm = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
            nk = 0
            for i_r, r in enumerate(ds_nm):
                if i_r < 140_000:
                    continue
                if i_r >= 210_000:
                    break
                src = str(r.get("source") or "").lower()
                if any(bad in src for bad in ("math_500", "test", "eval")):
                    continue
                if not any(ok_s in src for ok_s in ("amc", "aime", "olympiad", "math")):
                    continue
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("solution") or "").strip()
                ans = extract_math_boxed(sol)
                if not prob or not ans or not (1 <= len(ans) <= 32) or len(sol) < 1000:
                    continue
                if any(bad_tok in ans.lower() for bad_tok in ("proof", "qed", "shown")):
                    continue
                if 40 <= len(prob) <= 1800 and _is_clean_ood(prob):
                    bucket1.append({
                        "id": f"ood_math_{len(bucket1):02d}",
                        "source": f"NuminaMath-CoT:{src}",
                        "problem": prob,
                        "answer": ans,
                        "prompt": f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{prob}",
                    })
                    nk += 1
                if len(bucket1) >= 32:
                    break
            b1_sources["NuminaMath-CoT"] = nk
        except Exception as exc:
            print(f"[e21-ood-gate] WARNING NuminaMath-CoT OOD failed: {exc}", flush=True)

    # 1c. EleutherAI/hendrycks_math test non-MATH500 Level 5 (strictly deduped vs MATH-500!)
    if len(bucket1) < 32:
        hk = 0
        for sub_name in (
            "number_theory", "counting_and_probability", "intermediate_algebra",
            "geometry", "precalculus", "algebra", "prealgebra",
        ):
            if len(bucket1) >= 32:
                break
            try:
                ds_hm = load_dataset("EleutherAI/hendrycks_math", sub_name, split="test")
                for r in ds_hm:
                    if "5" not in str(r.get("level") or ""):
                        continue
                    prob = str(r.get("problem") or "").strip()
                    sol = str(r.get("solution") or "").strip()
                    ans = extract_math_boxed(sol)
                    if not prob or not ans or len(ans) > 32:
                        continue
                    if _is_clean_ood(prob):
                        bucket1.append({
                            "id": f"ood_math_{len(bucket1):02d}",
                            "source": f"hendrycks_non500:{sub_name}",
                            "problem": prob,
                            "answer": ans,
                            "prompt": f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{prob}",
                        })
                        hk += 1
                    if len(bucket1) >= 32:
                        break
            except Exception as exc:
                print(f"[e21-ood-gate] WARNING hendrycks_math/{sub_name} test failed: {exc}", flush=True)
        b1_sources["hendrycks_non500"] = hk

    # 1d. Deterministic hardcoded fallback if HF unreachable
    fb_m = 0
    for item in _E21_FALLBACK_OOD_MATH:
        if len(bucket1) >= 32:
            break
        if _is_clean_ood(item["problem"]):
            bucket1.append({
                "id": f"ood_math_{len(bucket1):02d}",
                "source": "fallback_ood_math",
                "problem": item["problem"],
                "answer": item["answer"],
                "prompt": f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{item['problem']}",
            })
            fb_m += 1
    if fb_m:
        b1_sources["fallback_ood_math"] = fb_m

    # --- Bucket 2 (32 items x 2 = 64 gens): Hard OOD Code with executable unit tests (MBPP+ / MBPP test) ---
    bucket2: List[Dict[str, Any]] = []
    b2_sources: Dict[str, int] = {}

    def _try_add_mbpp_row(r: Mapping[str, Any], source_tag: str) -> bool:
        spec = _extract_mbpp_ood_spec(r)
        if spec is None:
            return False
        desc = spec["desc"]
        ref_code = spec["ref_code"]
        setup_code = spec["setup_code"]
        test_code = spec["test_code"]
        sig_block = spec["sig_block"]
        if not _is_clean_ood(desc + "\n" + sig_block, check_he_12gram=True):
            return False
        # Verify reference solution passes its own test code before freezing into suite.json
        if ref_code and not _grade_ood_code_one(ref_code, test_code, setup_code=setup_code):
            return False

        prompt_str = (
            "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
            f"Problem:\n{desc}\n\n"
            f"Signature and example:\n```python\n{sig_block}\n```"
        )
        bucket2.append({
            "id": f"ood_code_{len(bucket2):02d}",
            "source": source_tag,
            "desc": desc,
            "setup_code": setup_code,
            "test_code": test_code,
            "prompt": prompt_str,
        })
        return True

    for repo, cfg, split, tag in (
        ("evalplus/mbppplus", None, "test", "evalplus/mbppplus"),
        ("google-research-datasets/mbpp", "sanitized", "test", "mbpp_sanitized_test"),
        ("google-research-datasets/mbpp", "full", "test", "mbpp_full_test"),
    ):
        if len(bucket2) >= 32:
            break
        try:
            ds_code = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            # Sort longer/richer problem statements first so we pick genuinely non-trivial OOD coding tasks
            rows_sorted = sorted(
                list(ds_code),
                key=lambda x: -(len(str(x.get("prompt") or x.get("text") or "")) + len(str(x.get("code") or ""))),
            )
            ck = 0
            for r in rows_sorted:
                if _try_add_mbpp_row(r, tag):
                    ck += 1
                if len(bucket2) >= 32:
                    break
            b2_sources[tag] = ck
        except Exception as exc:
            print(f"[e21-ood-gate] WARNING {tag} failed: {exc}", flush=True)

    fb_c = 0
    for item in _E21_FALLBACK_OOD_CODE:
        if len(bucket2) >= 32:
            break
        if _is_clean_ood(item["desc"], check_he_12gram=True):
            prompt_str = (
                "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
                f"Problem:\n{item['desc']}\n\n"
                f"Signature:\n```python\n{item['sig']}\n```"
            )
            bucket2.append({
                "id": f"ood_code_{len(bucket2):02d}",
                "source": "fallback_ood_code",
                "desc": item["desc"],
                "setup_code": "",
                "test_code": item["test"],
                "prompt": prompt_str,
            })
            fb_c += 1
    if fb_c:
        b2_sources["fallback_ood_code"] = fb_c

    # --- Bucket 3 (16 items x 4 = 64 gens): 16 Original Synthetic Adversarial Loop Probes ---
    bucket3 = [dict(p) for p in _E21_SYNTHETIC_ADVERSARIAL_PROBES]

    assert len(bucket1) == 32, f"Expected 32 Bucket 1 OOD Math items, got {len(bucket1)} (sources={b1_sources})"
    assert len(bucket2) == 32, f"Expected 32 Bucket 2 OOD Code items, got {len(bucket2)} (sources={b2_sources})"
    assert len(bucket3) == 16, f"Expected 16 Bucket 3 adversarial probes, got {len(bucket3)}"

    # Final fail-closed zero-leak assertion across ALL 80 prompts via TextDedupIndex
    leak_hits: List[str] = []
    for grp_name, grp in (("bucket1_math", bucket1), ("bucket2_code", bucket2), ("bucket3_probes", bucket3)):
        for it in grp:
            raw_body = _strip_prompt_boilerplate(it.get("problem") or it.get("desc") or it["prompt"])
            if forbidden_idx.is_contaminated(raw_body):
                leak_hits.append(f"{grp_name}:{it['id']}")
    assert len(leak_hits) == 0, f"OOD suite zero-leak assertion FAILED: leak_count={len(leak_hits)} ({leak_hits[:10]})"

    suite = {
        "version": "e21_ood_suite_v1",
        "n_gens_total": 192,
        "leak_count": 0,
        "forbidden_counts": forbid_counts,
        "bucket1_sources": b1_sources,
        "bucket2_sources": b2_sources,
        "bucket1_math": bucket1,
        "bucket2_code": bucket2,
        "bucket3_probes": bucket3,
    }
    suite_cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = suite_cache.with_name(f"{suite_cache.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_p.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    os.replace(tmp_p, suite_cache)
    return suite


def _extract_val128_fields(d: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not isinstance(d, Mapping):
        return {"comp": None, "ov_kl": None, "fw_max": None, "betas": {}}

    def _f(v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    comp = _f(d.get("composite")) if "composite" in d else _f(d.get("comp"))
    ov = d.get("overall")
    ov_kl = _f(ov.get("kl")) if isinstance(ov, Mapping) else None
    if ov_kl is None:
        ov_kl = _f(d.get("ov_kl")) if "ov_kl" in d else _f(d.get("overall_kl"))

    fw_max = _f(d.get("fw_max"))
    chans = d.get("channels")
    if fw_max is None and isinstance(chans, Mapping):
        fw_c = chans.get("fineweb")
        if isinstance(fw_c, Mapping):
            fw_max = _f(fw_c.get("max"))

    betas: Dict[str, float] = {}
    for dom in _E21_DOMAIN_ORDER:
        bv: Optional[float] = None
        if isinstance(chans, Mapping) and isinstance(chans.get(dom), Mapping):
            bv = _f(chans[dom].get("beta_top10"))
        if bv is None:
            for fk in _E21_DOMAIN_BETA_FLAT_KEYS.get(dom, ()):
                if fk in d:
                    bv = _f(d.get(fk))
                    if bv is not None:
                        break
        if bv is not None:
            betas[dom] = bv

    return {"comp": comp, "ov_kl": ov_kl, "fw_max": fw_max, "betas": betas}


def _extract_tail_1024_2048_kl(d: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(d, Mapping):
        return None
    for k in ("tail_1024_2048_kl", "kl_1024_2048", "tail_kl"):
        v = d.get(k)
        if v is not None and not isinstance(v, bool):
            try:
                fv = float(v)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                pass
    for nest_k in ("val_long_2048", "val_long", "pos_buckets", "buckets", "tail"):
        sub = d.get(nest_k)
        if isinstance(sub, Mapping):
            if nest_k in ("val_long_2048", "val_long"):
                inner = _extract_tail_1024_2048_kl(sub)
                if inner is not None:
                    return inner
            for bk in ("1024_2048", "tail_1024_2048", "kl"):
                val = sub.get(bk)
                if isinstance(val, Mapping):
                    val = val.get("kl")
                if val is not None and not isinstance(val, bool):
                    try:
                        fv = float(val)
                        if math.isfinite(fv):
                            return fv
                    except (TypeError, ValueError):
                        pass
    ov = d.get("overall")
    if isinstance(ov, Mapping) and ov.get("kl") is not None:
        try:
            fv = float(ov["kl"])
            if math.isfinite(fv):
                return fv
        except (TypeError, ValueError):
            pass
    return None


def evaluate_e21_ood_hard_gate(
    *,
    file_bytes: int,
    n_completed: int,
    n_missing: int,
    total_loops_3ch: int,
    total_truncs: int,
    val_128: Optional[Mapping[str, Any]] = None,
    unsloth_val_128: Optional[Mapping[str, Any]] = None,
    beta_upper: float = 0.994,
    n_expected: int = 192,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Exact E21 Hard Pass/Fail Disqualification Gate."""
    reasons: List[str] = []
    checks: Dict[str, Any] = {}

    size_ok = 0 < int(file_bytes) < _E21_MAX_GGUF_BYTES
    checks["size_ok"] = size_ok
    if not size_ok:
        reasons.append(f"file_bytes={file_bytes} >= {_E21_MAX_GGUF_BYTES}")

    comp_ok = (int(n_completed) == int(n_expected)) and (int(n_missing) == 0)
    checks["complete_ok"] = comp_ok
    if not comp_ok:
        reasons.append(f"incomplete_batch: n_completed={n_completed}/{n_expected} n_missing={n_missing}")

    loops_ok = int(total_loops_3ch) == 0
    truncs_ok = int(total_truncs) == 0
    checks["loops_ok"] = loops_ok
    checks["truncs_ok"] = truncs_ok
    if not loops_ok:
        reasons.append(f"total_loops_3ch={total_loops_3ch} > 0")
    if not truncs_ok:
        reasons.append(f"total_truncs={total_truncs} > 0")

    if isinstance(val_128, Mapping):
        cf = _extract_val128_fields(val_128)
        uf = _extract_val128_fields(unsloth_val_128)

        c_comp, u_comp = cf["comp"], uf["comp"]
        c_ov, u_ov = cf["ov_kl"], uf["ov_kl"]
        c_fw_max = cf["fw_max"]

        if u_comp is not None:
            comp_beat = (c_comp is not None) and (c_comp < u_comp)
            checks["val128_comp_beats_unsloth"] = comp_beat
            if not comp_beat:
                reasons.append(f"val128 comp={c_comp} not < u_comp={u_comp}")
        if u_ov is not None:
            ov_beat = (c_ov is not None) and (c_ov < u_ov)
            checks["val128_ov_kl_beats_unsloth"] = ov_beat
            if not ov_beat:
                reasons.append(f"val128 ov_kl={c_ov} not < u_ov_kl={u_ov}")

        fw_max_ok = (c_fw_max is not None) and (c_fw_max <= _E21_FW_MAX_CAP + 1e-12)
        checks["val128_fw_max_ok"] = fw_max_ok
        if not fw_max_ok:
            reasons.append(f"val128 fw_max={c_fw_max} > {_E21_FW_MAX_CAP}")

        beta_checks: Dict[str, Any] = {}
        all_betas_ok = True
        for dom in _E21_DOMAIN_ORDER:
            cb = cf["betas"].get(dom)
            ub = uf["betas"].get(dom, _E21_UNSLOTH_BETA_FALLBACK.get(dom))
            lo = (ub - 0.002) if ub is not None else None
            ok_d = bool(cb is not None and lo is not None and (lo - 1e-12) <= cb <= (beta_upper + 1e-12))
            beta_checks[dom] = {
                "passed": ok_d,
                "beta_top10": round(cb, 6) if cb is not None else None,
                "min_allowed": round(lo, 6) if lo is not None else None,
                "max_allowed": float(beta_upper),
            }
            if not ok_d:
                all_betas_ok = False
                reasons.append(f"beta_top10[{dom}]={cb} outside [{lo}, {beta_upper}]")
        checks["val128_beta_5dom_ok"] = all_betas_ok
        checks["val128_beta_domains"] = beta_checks

    return (len(reasons) == 0), reasons, checks


def compute_e21_j_ood_score(
    *,
    val_128: Optional[Mapping[str, Any]],
    unsloth_val_128: Optional[Mapping[str, Any]],
    val_long_2048: Optional[Mapping[str, Any]],
    unsloth_val_long_2048: Optional[Mapping[str, Any]],
    ood_math_mean_tok: float,
    unsloth_ood_math_mean_tok: Optional[float],
    ood_acc_128: float,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Pre-registered continuous E21 Champion Score J_OOD (lower = better)."""
    cf = _extract_val128_fields(val_128)
    uf = _extract_val128_fields(unsloth_val_128)

    comp = cf["comp"]
    u_comp = uf["comp"]
    tail_kl = _extract_tail_1024_2048_kl(val_long_2048)
    u_tail_kl = _extract_tail_1024_2048_kl(unsloth_val_long_2048)

    beta_devs: List[float] = []
    for dom in _E21_DOMAIN_ORDER:
        cb = cf["betas"].get(dom)
        ub = uf["betas"].get(dom, _E21_UNSLOTH_BETA_FALLBACK.get(dom))
        if cb is not None and ub is not None:
            beta_devs.append(abs(cb - ub))
    mean_beta_dev = float(np.mean(beta_devs)) if len(beta_devs) == len(_E21_DOMAIN_ORDER) else None

    len_ratio = (
        float(ood_math_mean_tok) / float(unsloth_ood_math_mean_tok)
        if (unsloth_ood_math_mean_tok is not None and float(unsloth_ood_math_mean_tok) > 0.0)
        else None
    )
    len_penalty = max(0.0, 0.92 - len_ratio) if len_ratio is not None else None

    components: Dict[str, Any] = {
        "comp": comp,
        "u_comp": u_comp,
        "comp_ratio": round(comp / u_comp, 6) if (comp is not None and u_comp and u_comp > 0) else None,
        "tail_1024_2048_kl": tail_kl,
        "u_tail_kl": u_tail_kl,
        "tail_kl_ratio": round(tail_kl / u_tail_kl, 6) if (tail_kl is not None and u_tail_kl and u_tail_kl > 0) else None,
        "mean_beta_dev": round(mean_beta_dev, 6) if mean_beta_dev is not None else None,
        "ood_math_mean_tok": round(float(ood_math_mean_tok), 2),
        "u_ood_math_mean_tok": round(float(unsloth_ood_math_mean_tok), 2) if unsloth_ood_math_mean_tok is not None else None,
        "len_ratio": round(len_ratio, 6) if len_ratio is not None else None,
        "len_penalty": round(len_penalty, 6) if len_penalty is not None else None,
        "ood_acc_128": round(float(ood_acc_128), 6),
    }

    if (
        comp is not None
        and u_comp is not None and u_comp > 0.0
        and tail_kl is not None
        and u_tail_kl is not None and u_tail_kl > 0.0
        and mean_beta_dev is not None
        and len_ratio is not None
    ):
        j_score = (
            0.35 * (comp / u_comp)
            + 0.25 * (tail_kl / u_tail_kl)
            + 0.15 * (mean_beta_dev / 0.015)
            + 0.15 * max(0.0, 0.92 - len_ratio)
            + 0.10 * (1.0 - float(ood_acc_128))
        )
        return round(float(j_score), 6), components
    return None, components


def cmd_e21_ood_gate(args: argparse.Namespace) -> None:
    """E21 Zero-Leak 192-Gen OOD Selection Gate + Hard Disqualification Gate + Continuous J_OOD Score."""
    t0 = time.time()
    gguf_path = Path(args.gguf)
    prep_dir = Path(args.prep_dir)
    val_long_dir_str = str(getattr(args, "val_long_dir", "") or "").strip()
    val_long_dir = Path(val_long_dir_str) if val_long_dir_str else None
    out_dir = Path(getattr(args, "out_dir", None) or getattr(args, "out", ""))
    cache_dir = Path(getattr(args, "cache", "/results/cache"))
    val64_dir = str(getattr(args, "val64_dir", "/results/sprint_jinja_prep_v2") or "")
    unsloth_ood_summary_str = str(getattr(args, "unsloth_ood_summary", "") or "").strip()
    s3_summary_str = str(getattr(args, "s3_summary", "") or "").strip()
    suite_cache = Path(getattr(args, "suite_cache", "/results/e21_ood_suite_v1/suite.json"))
    longcot_prompts_str = str(getattr(args, "longcot_prompts", "") or "").strip()
    if not longcot_prompts_str and val_long_dir is not None and (val_long_dir / "longcot_prompts.json").exists():
        longcot_prompts_str = str(val_long_dir / "longcot_prompts.json")
    bf16_dir_str = str(getattr(args, "bf16_dir", "") or "").strip()
    skip_val_eval = bool(getattr(args, "skip_val_eval", False))
    beta_upper = float(getattr(args, "beta_upper", 0.994))
    parallel = int(getattr(args, "parallel", 48))
    max_tokens = int(getattr(args, "max_tokens", 4096))
    seed_base = int(getattr(args, "seed_base", 202621))
    port = int(getattr(args, "port", 18968))
    work_s = int(getattr(args, "work_s", 1050))
    deadline_ts = t0 + max(120, work_s - 45)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or freeze the exact 192-gen zero-leak OOD suite (read tokenizer from local gguf_path first)
    suite = _build_or_load_e21_ood_suite(
        suite_cache,
        prep_dir,
        cache_dir,
        val64_dir=val64_dir,
        longcot_prompts=longcot_prompts_str,
        bf16_dir=bf16_dir_str,
        gguf_path=gguf_path,
    )
    bucket1 = suite["bucket1_math"]
    bucket2 = suite["bucket2_code"]
    bucket3 = suite["bucket3_probes"]

    # Resolve val_128 / val_long_2048 & Unsloth baselines BEFORE generation to size post-gen reserve accurately
    val_128: Optional[Dict[str, Any]] = None
    val_long_2048: Optional[Dict[str, Any]] = None
    u_val_128: Optional[Dict[str, Any]] = None
    u_val_long_2048: Optional[Dict[str, Any]] = None
    u_ood_math_mean_tok: Optional[float] = None

    def _resolve_summary_file(raw_s: str, default_name: str) -> Optional[Path]:
        if not raw_s:
            return None
        p = Path(raw_s)
        return (p / default_name) if p.is_dir() else p

    s3_sum_p = _resolve_summary_file(s3_summary_str, "e20_tail_opkl_summary.json")
    if s3_sum_p is not None and s3_sum_p.exists():
        s3 = json.loads(s3_sum_p.read_text(encoding="utf-8"))
        val_128 = s3.get("final_val128") or s3.get("val_128") or s3.get("val128")
        val_long_2048 = s3.get("final_val_long_2048") or s3.get("val_long_2048")
        u_val_128 = s3.get("unsloth_val128") or s3.get("unsloth_val_128")
        u_val_long_2048 = s3.get("unsloth_val_long_2048")

    unsloth_ood_sum_p = _resolve_summary_file(unsloth_ood_summary_str, "e21_ood_gate_summary.json")
    if unsloth_ood_sum_p is not None and unsloth_ood_sum_p.exists():
        uo = json.loads(unsloth_ood_sum_p.read_text(encoding="utf-8"))
        if uo.get("val_128"):
            u_val_128 = uo["val_128"]
        if uo.get("val_long_2048"):
            u_val_long_2048 = uo["val_long_2048"]
        if uo.get("ood_math_mean_tok") is not None:
            u_ood_math_mean_tok = float(uo["ood_math_mean_tok"])

    # Fallback Unsloth val_128 from prep_dir summary JSON
    if u_val_128 is None:
        for p_cand in (prep_dir / "prep_v3_summary.json", prep_dir / "v3_prep_summary.json"):
            if p_cand.exists():
                try:
                    ps = json.loads(p_cand.read_text(encoding="utf-8"))
                    if ps.get("unsloth_val_128"):
                        u_val_128 = ps["unsloth_val_128"]
                        break
                except Exception:
                    pass

    # Fallback Unsloth val_long_2048 from val_long_dir
    if u_val_long_2048 is None and val_long_dir is not None:
        u_vl_p = val_long_dir / "unsloth_val_long_2048.json"
        if u_vl_p.exists():
            try:
                u_vl_raw = json.loads(u_vl_p.read_text(encoding="utf-8"))
                u_val_long_2048 = u_vl_raw.get("val_long_2048") or u_vl_raw
                if u_val_128 is None and isinstance(u_vl_raw, dict) and u_vl_raw.get("val_128"):
                    u_val_128 = u_vl_raw["val_128"]
            except Exception:
                pass
        if u_val_long_2048 is None and (val_long_dir / "e21_longcot_summary.json").exists():
            try:
                ls = json.loads((val_long_dir / "e21_longcot_summary.json").read_text(encoding="utf-8"))
                if ls.get("unsloth_val_long_2048"):
                    raw_ul = ls["unsloth_val_long_2048"]
                    u_val_long_2048 = (
                        raw_ul.get("val_long_2048")
                        if isinstance(raw_ul, dict) and "val_long_2048" in raw_ul
                        else raw_ul
                    )
            except Exception:
                pass

    need_val128 = val_128 is None
    need_val_long = (val_long_dir is not None) and (val_long_2048 is None)
    need_val_eval = (not skip_val_eval) and (need_val128 or need_val_long)
    gen_deadline = deadline_ts - (150.0 if need_val_eval else 30.0)

    # Build 192 jobs (longest-first: Bucket 3 adversarial probes + Bucket 1 hard OOD math + Bucket 2 OOD code)
    jobs: List[Tuple[str, int, int, str]] = []
    for i, item in enumerate(bucket3):
        for sid in range(4):
            jobs.append(("ood_probe", i, sid, item["prompt"]))
    for i, item in enumerate(bucket1):
        for sid in range(2):
            jobs.append(("ood_math", i, sid, item["prompt"]))
    for i, item in enumerate(bucket2):
        for sid in range(2):
            jobs.append(("ood_code", i, sid, item["prompt"]))
    assert len(jobs) == 192, f"Expected 192 OOD jobs, got {len(jobs)}"

    # 2. Run all 192 gens via local llama-server + require_complete=True + 3-channel /tokenize audit
    ctx_size = max(6144, int(max_tokens) + 2048)
    t_gen = time.time()
    srv, log_path = _start_llama_server_e20(
        gguf_path, port=port, ctx_size=ctx_size, parallel=parallel, threads_http=16,
        reasoning_effort="low", ngl=99,
    )
    try:
        recs, batch_stats = _run_chat_and_health_batch(
            port,
            jobs,
            arm_name="e21_ood_gate",
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.95,
            top_k=40,
            seed_base=seed_base,
            parallel=parallel,
            deadline_ts=gen_deadline,
            require_complete=True,
            return_stats=True,
        )
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)
    gen_wall_s = round(time.time() - t_gen, 2)

    # 3. Grade Bucket 1 (OOD Math, 64 gens) & Bucket 2 (OOD Code, 64 gens)
    b1_recs = [r for r in recs if r["task"] == "ood_math"]
    b2_recs = [r for r in recs if r["task"] == "ood_code"]
    b3_recs = [r for r in recs if r["task"] == "ood_probe"]

    b1_ok = 0
    for r in b1_recs:
        gold = str(bucket1[int(r["idx"])]["answer"])
        pred = extract_math_boxed(r["content"]) or extract_math_boxed(r["reasoning_content"])
        ok = bool(pred is not None and (pred == extract_math_boxed(f"\\boxed{{{gold}}}") or math_answers_equiv_v2(pred, gold)))
        r["ood_passed"] = ok
        if ok:
            b1_ok += 1
    ood_math_mean_tok = float(np.mean([int(r["completion_tokens"]) for r in b1_recs])) if b1_recs else 0.0
    ood_math_acc = b1_ok / 64.0

    b2_args = [
        (r["content"], str(bucket2[int(r["idx"])]["test_code"]), str(bucket2[int(r["idx"])].get("setup_code") or ""))
        for r in b2_recs
    ]
    if b2_args:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            b2_flags = list(ex.map(lambda a: _grade_ood_code_one(*a), b2_args))
    else:
        b2_flags = []
    for r, ok in zip(b2_recs, b2_flags):
        r["ood_passed"] = bool(ok)
    b2_ok = sum(1 for x in b2_flags if x)
    ood_code_mean_tok = float(np.mean([int(r["completion_tokens"]) for r in b2_recs])) if b2_recs else 0.0
    ood_code_acc = b2_ok / 64.0
    ood_acc_128 = (b1_ok + b2_ok) / 128.0

    all_missing_jobs = list(batch_stats.get("missing_jobs") or [])
    bucket1_stats = _summarize_arm_recs(
        b1_recs,
        n_expected=64,
        require_complete=True,
        missing_jobs=[m for m in all_missing_jobs if m["task"] == "ood_math"],
    )
    bucket2_stats = _summarize_arm_recs(
        b2_recs,
        n_expected=64,
        require_complete=True,
        missing_jobs=[m for m in all_missing_jobs if m["task"] == "ood_code"],
    )
    bucket3_stats = _summarize_arm_recs(
        b3_recs,
        n_expected=64,
        require_complete=True,
        missing_jobs=[m for m in all_missing_jobs if m["task"] == "ood_probe"],
    )

    # 4. Run lazy evaluate_gguf_on_val_sets for any missing val set unless --skip-val-eval
    if need_val_eval:
        from nagi_quant.e20_core import evaluate_gguf_on_val_sets

        bf16_dir_p = Path(bf16_dir_str) if bf16_dir_str else None
        eval_out = evaluate_gguf_on_val_sets(
            gguf_path,
            prep_dir,
            val_long_dir=val_long_dir if (val_long_dir is not None and val_long_dir.exists()) else None,
            bf16_dir=bf16_dir_p,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        if need_val128:
            val_128 = eval_out.get("val_128") or eval_out.get("val128")
        if need_val_long:
            val_long_2048 = eval_out.get("val_long_2048") or eval_out.get("val_long")

    # 5. Hard Pass/Fail Disqualification Gate + Continuous Champion Score J_OOD
    file_bytes = int(gguf_path.stat().st_size)
    n_completed = int(batch_stats["n_completed"])
    n_missing = int(batch_stats["n_missing"])
    total_loops_3ch = int(batch_stats["n_loops"])
    total_truncs = int(batch_stats["n_truncs"])

    hard_pass, hard_fail_reasons, hard_gate_checks = evaluate_e21_ood_hard_gate(
        file_bytes=file_bytes,
        n_completed=n_completed,
        n_missing=n_missing,
        total_loops_3ch=total_loops_3ch,
        total_truncs=total_truncs,
        val_128=val_128,
        unsloth_val_128=u_val_128,
        beta_upper=beta_upper,
        n_expected=192,
    )
    j_ood_score, j_ood_components = compute_e21_j_ood_score(
        val_128=val_128,
        unsloth_val_128=u_val_128,
        val_long_2048=val_long_2048,
        unsloth_val_long_2048=u_val_long_2048,
        ood_math_mean_tok=ood_math_mean_tok,
        unsloth_ood_math_mean_tok=u_ood_math_mean_tok,
        ood_acc_128=ood_acc_128,
    )

    resp_gz = out_dir / "e21_ood_responses.jsonl.gz"
    with gzip.open(resp_gz, "wt", encoding="utf-8") as gf:
        for r in recs:
            gf.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: Dict[str, Any] = {
        "stage": "e21_ood_gate",
        "gguf": str(gguf_path),
        "gguf_name": gguf_path.name,
        "file_bytes": file_bytes,
        "gib": round(file_bytes / (1024**3), 5),
        "suite_cache": str(suite_cache),
        "suite_leak_count": int(suite.get("leak_count", 0)),
        "sampling": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "max_tokens": max_tokens,
            "ctx_size": ctx_size,
            "parallel": parallel,
            "seed_base": seed_base,
        },
        "n_expected": 192,
        "n_completed": n_completed,
        "n_missing": n_missing,
        "missing_runaways": int(batch_stats["missing_runaways"]),
        "complete_ok": bool(batch_stats["complete_ok"]),
        "total_loops_3ch": total_loops_3ch,
        "total_truncs": total_truncs,
        "loop_reasons": batch_stats["loop_reasons"],
        "ood_math_ok": b1_ok,
        "ood_math_n": 64,
        "ood_math_acc": round(ood_math_acc, 4),
        "ood_math_mean_tok": round(ood_math_mean_tok, 2),
        "ood_code_ok": b2_ok,
        "ood_code_n": 64,
        "ood_code_acc": round(ood_code_acc, 4),
        "ood_code_mean_tok": round(ood_code_mean_tok, 2),
        "ood_acc_128": round(ood_acc_128, 4),
        "buckets": {
            "bucket1_math": bucket1_stats,
            "bucket2_code": bucket2_stats,
            "bucket3_probes": bucket3_stats,
        },
        "val_128": val_128,
        "val_long_2048": val_long_2048,
        "beta_upper": beta_upper,
        "hard_pass": hard_pass,
        "hard_fail_reasons": hard_fail_reasons,
        "hard_gate_checks": hard_gate_checks,
        "j_ood_score": j_ood_score,
        "j_ood_components": j_ood_components,
        "responses_path": str(resp_gz),
        "gen_wall_s": gen_wall_s,
        "wall_s": round(time.time() - t0, 2),
    }
    sum_path = out_dir / "e21_ood_gate_summary.json"
    tmp_s = sum_path.with_name(f"{sum_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_s, sum_path)
    print(
        f"[e21-ood-gate] {'HARD_PASS' if hard_pass else 'HARD_FAIL'} in {summary['wall_s']}s | "
        f"completed={n_completed}/192 loops={total_loops_3ch} truncs={total_truncs} "
        f"ood_math={b1_ok}/64 ({100*ood_math_acc:.1f}%, tok={ood_math_mean_tok:.0f}) "
        f"ood_code={b2_ok}/64 ({100*ood_code_acc:.1f}%) ood_acc_128={100*ood_acc_128:.2f}% | "
        f"J_OOD={j_ood_score} | fails={hard_fail_reasons}",
        flush=True,
    )
