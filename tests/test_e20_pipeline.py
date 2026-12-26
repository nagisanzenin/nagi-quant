"""Fast unit & empirical tests for E20 3-channel loop detector, R1-R4 onset truncation,
GGUF output_norm scaler, canary/hard-smoke logic, pooled_eval_v2 flush+SIGTERM+sorting, and Modal wiring.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import shlex
import signal
import struct
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

from nagi_quant import e20_pipeline, run_sprint
from nagi_quant.e20_pipeline import (
    _choose_canary_branch,
    detect_onpolicy_repeat_onset,
    fisher_exact_two_sided,
    patch_gguf_output_norm_scale,
    run_e20_hard_smoke,
    select_onpolicy_pool,
)
from nagi_quant.eval_harness import analyze_generation_health
from nagi_quant.post_rco_codecs import TYPE_F32, read_gguf_index, read_tensor_raw
from nagi_quant.run_sprint import _sort_pooled_eval_jobs, cmd_pooled_eval_v2


# ---------------------------------------------------------------------------
# 1. 3-Channel Loop Detector (Synthetic + Empirical Unsloth 0/2792 & E19 3/2754)
# ---------------------------------------------------------------------------

def test_3channel_loop_detector_synthetic_channels_and_clean_zero_fp() -> None:
    # Channel 1: 16-gram repeat >= 5 (both text mode and legacy token_sequences mode)
    phrase16 = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"
    text_16g = "Intro sentence here. " + ((phrase16 + " ") * 6)
    h1 = analyze_generation_health(text_16g, completion_tokens=300, max_tokens=2048)
    assert h1["is_loop"] is True
    assert h1["loop_reason"] == "16gram"
    assert h1["is_truncated"] is False

    # Legacy batch token_sequences compatibility
    seq_rep = list(range(100, 116)) * 5
    seq_ok = list(range(200, 300))
    hb = analyze_generation_health([seq_rep, seq_ok])
    assert hb["infinite_loop_rate"] == pytest.approx(0.5)
    assert hb["mean_tokens"] == pytest.approx(90.0)
    assert hb["n_loops"] == 1
    assert hb["loop_reasons"]["16gram"] == 1

    # Channel 2a: ??? uncertainty spiral
    text_qmark = ("Reasoning about edge cases. " * 20) + ("??? " * 12)
    h2a = analyze_generation_health(text_qmark, completion_tokens=600, max_tokens=2048)
    assert h2a["is_loop"] is True
    assert h2a["loop_reason"] == "motif"

    # Channel 2b: (??) spiral (>= 6 consecutive)
    text_pqq = ("Checking formula consistency. " * 25) + ("(??) " * 7)
    h2b = analyze_generation_health(text_pqq, completion_tokens=550, max_tokens=2048)
    assert h2b["is_loop"] is True
    assert h2b["loop_reason"] == "motif"

    # Channel 2c: short 1-8 char motif covering > 30% of last 512 chars
    text_motif = ("Initial setup ok.\n" * 40) + ("hmm " * 140)
    h2c = analyze_generation_health(text_motif, completion_tokens=600, max_tokens=2048)
    assert h2c["is_loop"] is True
    assert h2c["loop_reason"] == "motif"

    # P0-5 regression: early short (<30%) repeat in tail MUST NOT mask a >30% motif loop behind it!
    filler = "NormalAnalysisBlockWithNoWhitespaceSeparators0123456789" * 6
    early_short = "ab" * 16  # 32 chars (~6% of 512), matches m=2 repeat regex
    late_loop = "cd" * 100   # 200 chars (~39% of 512), matches same m=2 regex
    tail_masked = early_short + filler[: (512 - len(early_short) - len(late_loop))] + late_loop
    assert len(tail_masked) == 512
    h2_masked = analyze_generation_health(("Prefix context. " * 100) + tail_masked, completion_tokens=700, max_tokens=2048)
    assert h2_masked["is_loop"] is True
    assert h2_masked["loop_reason"] == "motif"

    # Channel 3: +2 odd-integer arithmetic counting spiral (>= 25 ints, ct >= 1024)
    odd_run = ", ".join(str(154037 + 2 * i) for i in range(30))
    text_arith = ("Let's test prime candidates: " * 20) + odd_run
    h3 = analyze_generation_health(text_arith, completion_tokens=1500, max_tokens=8192)
    assert h3["is_loop"] is True
    assert h3["loop_reason"] == "arithmetic_spiral"

    # Truncation detection
    ht = analyze_generation_health("Normal short ending.", completion_tokens=2046, max_tokens=2048)
    assert ht["is_loop"] is False
    assert ht["loop_reason"] == ""
    assert ht["is_truncated"] is True

    # Clean math + Python code -> 0 FP
    clean_math = (
        "Let $x^2 + 3x - 10 = 0$. Factoring gives $(x+5)(x-2)=0$, so $x \\in \\{-5, 2\\}$. "
        "Notice $\\mathbf{v}_1 = (1, 2, 3)$ and $\\mathbf{v}_2 = (4, 5, 6)$ give dot product $32$. "
        "Wait, is that right ??? Yes! Check $1\\cdot4 + 2\\cdot5 + 3\\cdot6 = 4+10+18 = 32$.\n"
        "\\boxed{32}"
    )
    clean_code = (
        "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n"
        "    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n"
        "    return True\n```"
    )
    for txt in (clean_math, clean_code):
        hc = analyze_generation_health(txt, completion_tokens=1200, max_tokens=8192)
        assert hc["is_loop"] is False and hc["loop_reason"] == ""


def test_3channel_loop_detector_empirical_archived_receipts() -> None:
    u_path = Path("/Users/quanduong/.gemini/antigravity/scratch/nagi-quant-lab/receipts/gold_n3/unsloth/raw_responses.jsonl.gz")
    e_path = Path("/Users/quanduong/.gemini/antigravity/scratch/nagi-quant-lab/receipts/gold_n3/e19/raw_responses.jsonl.gz")
    if not (u_path.exists() and e_path.exists()):
        pytest.skip("Archived Gold n=3 receipts not present locally")

    u_recs = [json.loads(line) for line in gzip.open(u_path, "rt", encoding="utf-8")]
    assert len(u_recs) == 2792
    u_hits = []
    for r in u_recs:
        txt = ((r.get("reasoning_content") or "") + "\n" + (r.get("content") or "")).strip()
        h = analyze_generation_health(txt, completion_tokens=r.get("completion_tokens"), max_tokens=8192)
        if h["is_loop"]:
            u_hits.append((r["task"], r["idx"], r.get("sample_id", 0), h["loop_reason"]))
    assert u_hits == [], f"Expected 0 FP on Unsloth 2,792 gens, got {u_hits}"

    e_recs = [json.loads(line) for line in gzip.open(e_path, "rt", encoding="utf-8")]
    assert len(e_recs) == 2754
    e_hits = {}
    for r in e_recs:
        txt = ((r.get("reasoning_content") or "") + "\n" + (r.get("content") or "")).strip()
        h = analyze_generation_health(txt, completion_tokens=r.get("completion_tokens"), max_tokens=8192)
        if h["is_loop"]:
            e_hits[(r["task"], r["idx"], r.get("sample_id", 0))] = h["loop_reason"]
    assert set(e_hits.keys()) == {("he", 145, 1), ("he", 145, 2), ("he", 39, 2)}
    assert e_hits[("he", 145, 1)] == "motif"
    assert e_hits[("he", 145, 2)] == "motif"
    assert e_hits[("he", 39, 2)] == "arithmetic_spiral"


# ---------------------------------------------------------------------------
# 2. Pre-Teacher On-Policy Prefix Truncation Rules R1-R4
# ---------------------------------------------------------------------------

def test_detect_onpolicy_repeat_onset_rules_r1_r2_r3_r4() -> None:
    # R1: 1-gram repeat >= 4 at onset=2 -> cut_idx = 2 + 2 = 4 (and >= 3 for '?' token)
    cut, reason = detect_onpolicy_repeat_onset([10, 20, 99, 99, 99, 99], "")
    assert (cut, reason) == (4, "R1_short_repeat")
    cut_q, reason_q = detect_onpolicy_repeat_onset([10, 20, 88, 88, 88], "a b ??? ??? ???", token_texts=["a", " b", " ???", " ???", " ???"])
    assert (cut_q, reason_q) == (4, "R1_short_repeat")
    # R1 skips pure whitespace/digits/delimiters (e.g., 0.00005)
    assert detect_onpolicy_repeat_onset([1, 2, 15, 15, 15, 15, 3], "0.00005", token_texts=["0", ".", "0", "0", "0", "0", "5"]) == (None, "")

    # R1: 2-gram repeat >= 3 at onset=1 -> cut_idx = 1 + 2*2 = 5
    cut2, reason2 = detect_onpolicy_repeat_onset([7, 11, 12, 11, 12, 11, 12, 99], "")
    assert (cut2, reason2) == (5, "R1_short_repeat")

    # R2: token 55 ("???") occurs 8 times inside 32-token window (non-consecutive so R1 does NOT trigger)
    # indices of 55: 1, 4, 7, 10, 13, 16, 19, 22 -> 3rd occ is idx 7 -> cut_idx = 8
    seq_r2: List[int] = []
    tt_r2: List[str] = []
    for k in range(25):
        if k % 3 == 1 and k <= 22:
            seq_r2.append(55)
            tt_r2.append("???")
        else:
            seq_r2.append(1000 + k)
            tt_r2.append(f"word{k}")
    cut_r2, reason_r2 = detect_onpolicy_repeat_onset(seq_r2, "".join(tt_r2), token_texts=tt_r2)
    assert (cut_r2, reason_r2) == (8, "R2_window_flood")

    # R2 exclusion: pure whitespace, delimiters, digits, and stopwords skipped (no FP!)
    seq_ws = [500 if (k % 3 == 1) else (2000 + k) for k in range(25)]
    tt_ws = [" " if (k % 3 == 1) else f"x{k}" for k in range(25)]
    assert detect_onpolicy_repeat_onset(seq_ws, "".join(tt_ws), token_texts=tt_ws) == (None, "")
    tt_comma = ["," if (k % 3 == 1) else f"tok{k}" for k in range(25)]
    assert detect_onpolicy_repeat_onset(seq_ws, "".join(tt_comma), token_texts=tt_comma) == (None, "")

    # R3: back-to-back 24-gram repeat without crossing Harmony control token -> cut at start of 2nd occ
    gram24 = list(range(301, 325))
    seq_r3 = [1, 2, 3] + gram24 + gram24 + [501]
    cut_r3, reason_r3 = detect_onpolicy_repeat_onset(seq_r3, "")
    assert (cut_r3, reason_r3) == (27, "R3_long_cycle")

    # R3 MUST NOT amputate <|channel|>final when identical 24-gram crosses Harmony control tokens (>=200000)!
    seq_r3_harm = [1, 2, 3] + gram24 + [200007, 200006, 200005, 200008] + gram24 + [501]
    assert detect_onpolicy_repeat_onset(seq_r3_harm, "") == (None, "")

    # R4a: strictly constant non-zero step (+2) for >= 10 ints -> right after 4th int
    tok_texts_r4 = ["try "] + [f"{101 + 2 * i}, " for i in range(11)]
    tok_ids_r4 = list(range(600, 600 + len(tok_texts_r4)))
    cut_r4, reason_r4 = detect_onpolicy_repeat_onset(tok_ids_r4, "".join(tok_texts_r4), token_texts=tok_texts_r4)
    assert reason_r4 == "R4_numeric_spiral"
    assert cut_r4 == 5  # keeps "try 101, 103, 105, 107, " (right after 4th int 107)

    # R4 non-FP: short 1,2,3,4,5,6 and 12 small_primes must NOT trigger!
    short_txt = "1, 2, 3, 4, 5, 6 and small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)"
    short_ids = list(range(900, 900 + len(short_txt.split())))
    assert detect_onpolicy_repeat_onset(short_ids, short_txt, token_texts=[w + " " for w in short_txt.split()]) == (None, "")

    # Clean trajectory -> (None, "")
    clean_toks = list(range(800, 860))
    clean_tt = [f"word{i} " for i in range(60)]
    assert detect_onpolicy_repeat_onset(clean_toks, "".join(clean_tt), token_texts=clean_tt) == (None, "")


def test_detect_onpolicy_repeat_onset_empirical_unsloth_and_e19() -> None:
    """P0-1 empirical verification on real archived Unsloth (2,792) & E19 loops: <3% FP/domain, <1% cut<128, 3/3 E19 >=400."""
    u_path = Path("/Users/quanduong/.gemini/antigravity/scratch/nagi-quant-lab/receipts/gold_n3/unsloth/raw_responses.jsonl.gz")
    e_path = Path("/Users/quanduong/.gemini/antigravity/scratch/nagi-quant-lab/receipts/gold_n3/e19/raw_responses.jsonl.gz")
    if not (u_path.exists() and e_path.exists()):
        pytest.skip("Archived Gold n=3 receipts not present locally")

    tok_path = Path("/Users/quanduong/.cache/nagi_tok/qwen3.8-27b/tokenizer.json")
    if tok_path.exists():
        from tokenizers import Tokenizer

        bpe = Tokenizer.from_file(str(tok_path))
        vocab = bpe.get_vocab()
        id_to_tok = [""] * (max(vocab.values()) + 1)
        for s, i in vocab.items():
            id_to_tok[i] = s

        def _enc(rc: str, ct: str):
            ids: List[int] = []
            if rc:
                ids.append(200005)
                ids.extend(bpe.encode("analysis").ids)
                ids.append(200008)
                ids.extend(bpe.encode(rc).ids)
                ids.append(200007)
            ids.extend([200006])
            ids.extend(bpe.encode("assistant").ids)
            ids.append(200005)
            ids.extend(bpe.encode("final").ids)
            ids.append(200008)
            ids.extend(bpe.encode(ct).ids)
            tts = e20_pipeline._decode_bpe_tokens(ids, id_to_tok)
            return ids, "".join(tts), tts
    else:
        import re as _re

        pat = _re.compile(r" ?\?{2,}| ?[A-Za-z]+|\d{1,3}| ?[^\sA-Za-z0-9\?]+|\s+")
        vmap: Dict[str, int] = {}

        def _enc(rc: str, ct: str):
            ids: List[int] = []
            tts: List[str] = []
            for seg, ctrl in ((rc, (200005, 200008, 200007)), (ct, (200006, 200005, 200008))):
                if seg:
                    ids.append(ctrl[0]); tts.append("\n")
                    for m in pat.finditer(seg):
                        piece = m.group(0)
                        ids.append(vmap.setdefault(piece, len(vmap) + 1))
                        tts.append(piece)
            return ids, "".join(tts), tts

    by_task: Dict[str, Dict[str, int]] = {}
    for line in gzip.open(u_path, "rt", encoding="utf-8"):
        r = json.loads(line)
        t = r["task"]
        ent = by_task.setdefault(t, {"n": 0, "fp": 0, "lt128": 0})
        ent["n"] += 1
        ids, txt, tts = _enc(r.get("reasoning_content") or "", r.get("content") or "")
        cut, _reason = detect_onpolicy_repeat_onset(ids, txt, token_texts=tts)
        if cut is not None:
            ent["fp"] += 1
            if cut < 128:
                ent["lt128"] += 1

    for t, ent in by_task.items():
        fp_rate = ent["fp"] / max(1, ent["n"])
        lt128_rate = ent["lt128"] / max(1, ent["n"])
        assert fp_rate < 0.03, f"Unsloth {t} FP rate {fp_rate:.4f} >= 3% ({ent})"
        assert lt128_rate < 0.01, f"Unsloth {t} cut<128 rate {lt128_rate:.4f} >= 1% ({ent})"

    e_targets = {("he", 39, 2), ("he", 145, 1), ("he", 145, 2)}
    caught: Dict[tuple, tuple] = {}
    for line in gzip.open(e_path, "rt", encoding="utf-8"):
        r = json.loads(line)
        k = (r["task"], r["idx"], r.get("sample_id", 0))
        if k in e_targets:
            ids, txt, tts = _enc(r.get("reasoning_content") or "", r.get("content") or "")
            cut, reason = detect_onpolicy_repeat_onset(ids, txt, token_texts=tts)
            caught[k] = (cut, reason)
    assert set(caught.keys()) == e_targets
    for k, (cut, reason) in caught.items():
        assert cut is not None and cut >= 400, f"E19 real loop {k} bad onset: cut={cut} reason={reason}"


def test_select_onpolicy_pool_enforces_20pct_truncated_cap() -> None:
    cands: List[Dict[str, Any]] = []
    # Case 1: Only 6 natural per domain (18 natural total) + 15 truncated per domain, target 30
    # Strict realized cap: n_tr / (n_nat + n_tr) <= 0.20 -> n_tr <= int(18 * 0.20 / 0.80) = 4 (4/22 = 18.18% <= 20%!)
    for dom in ("harmony_code", "harmony_math", "harmony_sci_chat"):
        for i in range(6):
            cands.append({"domain": dom, "id": f"{dom}_nat_{i}", "was_truncated_onset": False})
        for i in range(15):
            cands.append({"domain": dom, "id": f"{dom}_tr_{i}", "was_truncated_onset": True})
    picked = select_onpolicy_pool(
        cands,
        {"harmony_code": 10, "harmony_math": 10, "harmony_sci_chat": 10},
        max_trunc_frac=0.20,
    )
    n_tr = sum(1 for c in picked if c["was_truncated_onset"])
    n_nat = sum(1 for c in picked if not c["was_truncated_onset"])
    assert n_nat == 18
    assert n_tr == 4
    assert n_tr / len(picked) <= 0.20

    # Case 2: 8 natural per domain (24 natural total) + 15 truncated per domain, target 30 -> 24 nat + 6 tr = 30 (20.0%)
    cands2: List[Dict[str, Any]] = []
    for dom in ("harmony_code", "harmony_math", "harmony_sci_chat"):
        for i in range(8):
            cands2.append({"domain": dom, "id": f"{dom}_nat_{i}", "was_truncated_onset": False})
        for i in range(15):
            cands2.append({"domain": dom, "id": f"{dom}_tr_{i}", "was_truncated_onset": True})
    picked2 = select_onpolicy_pool(
        cands2,
        {"harmony_code": 10, "harmony_math": 10, "harmony_sci_chat": 10},
        max_trunc_frac=0.20,
    )
    n_tr2 = sum(1 for c in picked2 if c["was_truncated_onset"])
    assert len(picked2) == 30
    assert n_tr2 == 6
    assert n_tr2 / len(picked2) <= 0.20


# ---------------------------------------------------------------------------
# 3. Byte-Exact GGUF output_norm.weight Scaler (Zero Source Mutation)
# ---------------------------------------------------------------------------

def _write_tiny_gguf(path: Path, norm_vec: np.ndarray, extra_vec: np.ndarray) -> None:
    """Write a valid minimal GGUF v3 file containing `output_norm.weight` and `blk.0.attn_norm.weight` (F32)."""
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    align = 32
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)  # version
    header += struct.pack("<Q", 2)  # n_tensors
    header += struct.pack("<Q", 1)  # n_kv
    # KV: general.alignment = 32 (UINT32 = 4)
    header += _pack_str("general.alignment") + struct.pack("<II", 4, align)

    b0 = np.ascontiguousarray(norm_vec, dtype=np.float32).tobytes()
    b1 = np.ascontiguousarray(extra_vec, dtype=np.float32).tobytes()
    off0 = 0
    off1 = ((len(b0) + align - 1) // align) * align

    # Tensor 0: output_norm.weight
    header += _pack_str("output_norm.weight")
    header += struct.pack("<I", 1) + struct.pack("<Q", len(norm_vec))
    header += struct.pack("<I", TYPE_F32) + struct.pack("<Q", off0)
    # Tensor 1: blk.0.attn_norm.weight
    header += _pack_str("blk.0.attn_norm.weight")
    header += struct.pack("<I", 1) + struct.pack("<Q", len(extra_vec))
    header += struct.pack("<I", TYPE_F32) + struct.pack("<Q", off1)

    pad_hdr = ((len(header) + align - 1) // align) * align - len(header)
    pad_t0 = off1 - len(b0)
    path.write_bytes(bytes(header) + (b"\x00" * pad_hdr) + b0 + (b"\x00" * pad_t0) + b1)


def test_patch_gguf_output_norm_scale_preserves_bytes_and_leaves_source_untouched(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    w_norm = np.array([1.0, 2.0, -3.0, 4.0, 0.5, -1.5, 2.5, 3.5], dtype=np.float32)
    w_other = np.array([9.0, 8.0, 7.0, 6.0], dtype=np.float32)
    _write_tiny_gguf(src, w_norm, w_other)
    src_bytes_before = src.read_bytes()

    meta = patch_gguf_output_norm_scale(str(src), str(dst), scale=1.015)

    assert src.read_bytes() == src_bytes_before, "Source GGUF was mutated!"
    assert dst.stat().st_size == src.stat().st_size == meta["file_bytes"]
    assert abs(meta["norm_ratio"] - 1.015) < 1e-4

    _, tidx = read_gguf_index(dst)
    with open(dst, "rb") as f:
        got_norm = read_tensor_raw(f, tidx["output_norm.weight"]).view(np.float32)
        got_other = read_tensor_raw(f, tidx["blk.0.attn_norm.weight"]).view(np.float32)
    np.testing.assert_allclose(got_norm, w_norm * 1.015, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(got_other, w_other)

    with pytest.raises(ValueError):
        patch_gguf_output_norm_scale(str(src), str(src), scale=1.015)


# ---------------------------------------------------------------------------
# 4. Canary Decision Logic & Hard Smoke Fail-Fast
# ---------------------------------------------------------------------------

def test_canary_fisher_and_branch_selection() -> None:
    # Identical arms -> p = 1.0
    assert fisher_exact_two_sided(0, 32, 0, 32) == pytest.approx(1.0)
    # 0/32 vs 10/32 -> highly significant p < 0.001
    assert fisher_exact_two_sided(0, 32, 10, 22) < 0.001

    a_clean = {"n": 32, "n_loops": 0, "n_truncs": 0}
    b_bad = {"n": 32, "n_loops": 6, "n_truncs": 2}
    c_better = {"n": 32, "n_loops": 1, "n_truncs": 0}
    sb_ok = {"n": 172, "n_loops": 0, "n_truncs": 0, "he164_pct": 89.0, "he116_ok": 8}

    br1, _ = _choose_canary_branch(a_clean, b_bad, c_better, sb_ok)
    assert br1 == "reuse_s1a"

    br2, _ = _choose_canary_branch({"n": 32, "n_loops": 2, "n_truncs": 0}, b_bad, c_better, None)
    assert br2 == "rebuild_s2_zeronope"

    br3, _ = _choose_canary_branch({"n": 32, "n_loops": 6, "n_truncs": 4}, b_bad, c_better, None)
    assert br3 == "rebuild_a1_minimal"


def test_run_e20_hard_smoke_aborts_stage_b_on_stage_a_loop(tmp_path: Path) -> None:
    fake_benches = {
        "math500": [{"problem": f"p{i}", "answer": "1"} for i in range(500)],
        "mmlu_pro_stem": [{"question": f"q{i}", "options": ["a", "b"], "answer": "A", "category": "engineering" if i >= 170 else "biology"} for i in range(200)],
        "humaneval": [{"task_id": f"HE/{i}", "prompt": f"def f{i}(): pass", "test": "", "entry_point": f"f{i}"} for i in range(164)],
        "json200": [],
    }
    calls: List[str] = []

    def _fake_batch(port, jobs, *, arm_name, max_tokens, **kw):
        calls.append(arm_name)
        recs = []
        for k, (tk, idx, sid, _p) in enumerate(jobs):
            is_bad = (arm_name == "stage_a" and k == 0)
            recs.append({
                "arm": arm_name, "task": tk, "idx": idx, "sample_id": sid,
                "prompt_tokens": 50, "completion_tokens": 4096 if is_bad else 100,
                "max_tokens": max_tokens, "reasoning_content": "", "content": "ok",
                "is_loop": is_bad, "loop_reason": "motif" if is_bad else "",
                "is_truncated": is_bad, "channels": {"16gram": False, "motif": is_bad, "arithmetic_spiral": False},
            })
        return recs

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    with (
        patch.object(e20_pipeline, "_load_eval_benchmarks", return_value=fake_benches),
        patch.object(e20_pipeline, "_start_llama_server_e20", return_value=(object(), tmp_path / "srv.log")),
        patch.object(e20_pipeline, "_stop_llama_server"),
        patch.object(e20_pipeline, "_run_chat_and_health_batch", side_effect=_fake_batch),
    ):
        res = run_e20_hard_smoke(str(gguf), "", str(tmp_path / "smoke"), str(tmp_path / "cache"))
    assert calls == ["stage_a"], f"Stage B should have been aborted immediately! calls={calls}"
    assert res["pass"] is False and res["aborted_after_stage_a"] is True
    assert res["n_completed"] == 36 and res["total_loops"] == 1


# ---------------------------------------------------------------------------
# 5. cmd_pooled_eval_v2 Longest-First Ordering + Flush-on-4 + SIGTERM Flush
# ---------------------------------------------------------------------------

def test_pooled_eval_v2_longest_first_puts_mmlu_engineering_before_biology() -> None:
    base_jobs = [
        ("math", 0, "short math", 8192),
        ("math", 1, "a much longer math problem " * 10, 8192),
        ("mmlu", 0, "very long biology prompt " * 20, 8192),   # biology [0..24]
        ("mmlu", 12, "another biology prompt " * 15, 8192),
        ("mmlu", 170, "short eng prompt", 8192),               # engineering [170..199]
        ("mmlu", 185, "longer eng prompt " * 5, 8192),         # engineering [170..199]
        ("he", 0, "short he", 8192),
        ("he", 1, "longer humaneval function body " * 8, 8192),
    ]
    ordered = _sort_pooled_eval_jobs(base_jobs)

    math_idxs = [x[1] for x in ordered if x[0] == "math"]
    mmlu_idxs = [x[1] for x in ordered if x[0] == "mmlu"]
    he_idxs = [x[1] for x in ordered if x[0] == "he"]

    assert math_idxs == [1, 0]
    assert mmlu_idxs[:2] == [185, 170], f"Engineering [170..199] must precede biology! got {mmlu_idxs}"
    assert mmlu_idxs[2:] == [0, 12]
    assert he_idxs == [1, 0]


def test_pooled_eval_v2_flush_every_4_and_sigterm_preserves_buffered_items(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_out"
    gguf = tmp_path / "dummy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)

    fake_benches = {
        "math500": [{"problem": f"p{i}", "answer": "1"} for i in range(6)],
        "mmlu_pro_stem": [],
        "humaneval": [],
        "json200": [],
    }
    fsync_calls: List[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    done_counter = {"n": 0}
    lock = threading.Lock()
    gate_block = threading.Event()

    def _fake_chat(port, prompt, max_tokens, **kw):
        with lock:
            done_counter["n"] += 1
            cur = done_counter["n"]
        if cur <= 5:
            # First 5 finish quickly (4 trigger flush_every=4, 5th stays buffered until SIGTERM!)
            time.sleep(0.01 * cur)
            if cur == 5:
                # Fire SIGTERM shortly after 5th completes so it tests SIGTERM flushing buffered 5th item!
                threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
            return ("\\boxed{1}", "", 20, 50)
        # 6th hangs until cancelled/unblocked
        gate_block.wait(timeout=5.0)
        return ("\\boxed{1}", "", 20, 50)

    args = argparse.Namespace(
        out=str(out_dir),
        cache=str(tmp_path / "cache"),
        gguf=str(gguf),
        parallel=2,
        threads_http=2,
        ctx_size=2048,
        max_tokens=1024,
        tasks="math",
        math_start=0,
        math_end=6,
        n_samples=1,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        seed_base=42,
        reasoning_effort="low",
        port=18999,
    )

    try:
        with (
            patch.object(run_sprint, "_load_eval_benchmarks", return_value=fake_benches),
            patch.object(run_sprint, "_start_llama_server_v2", return_value=(object(), tmp_path / "s.log")),
            patch.object(run_sprint, "_stop_llama_server") as mock_stop,
            patch.object(run_sprint, "_chat_one_full", side_effect=_fake_chat),
            patch("os.fsync", side_effect=_spy_fsync),
        ):
            with pytest.raises(SystemExit) as exc_info:
                cmd_pooled_eval_v2(args)
            assert exc_info.value.code == 143
            assert mock_stop.called
    finally:
        gate_block.set()

    ckpt = out_dir / "pooled_ckpt.jsonl"
    assert ckpt.exists()
    lines = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 5, f"Expected all 5 completed items flushed across flush_every=4 + SIGTERM, got {len(lines)}"
    assert len(fsync_calls) >= 2, f"Expected >=2 fsync flushes (at 4 + SIGTERM), got {len(fsync_calls)}"


def test_pooled_eval_v2_sigterm_drains_successful_futures_alongside_connection_reset(tmp_path: Path) -> None:
    """P0-4 regression: sibling ConnectionResetError during SIGTERM must NOT lose successful futures in done_futs."""
    out_dir = tmp_path / "eval_out_p04"
    gguf = tmp_path / "dummy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)

    fake_benches = {
        "math500": [{"problem": f"p{i}", "answer": "1"} for i in range(4)],
        "mmlu_pro_stem": [],
        "humaneval": [],
        "json200": [],
    }
    barrier = threading.Barrier(3, timeout=5.0)
    call_idx = {"n": 0}
    lock = threading.Lock()

    class _FakeProc:
        def __init__(self) -> None:
            self.dead = False

        def poll(self):
            return -15 if self.dead else None

    fake_srv = _FakeProc()

    def _fake_chat(port, prompt, max_tokens, **kw):
        with lock:
            call_idx["n"] += 1
            cid = call_idx["n"]
        if cid <= 3:
            barrier.wait()
            if cid == 1:
                fake_srv.dead = True
                os.kill(os.getpid(), signal.SIGTERM)
                raise ConnectionResetError("Connection reset by peer (llama-server SIGTERM)")
            return ("\\boxed{1}", "", 20, 50)
        time.sleep(0.5)
        raise ConnectionResetError("Connection reset by peer")

    args = argparse.Namespace(
        out=str(out_dir),
        cache=str(tmp_path / "cache"),
        gguf=str(gguf),
        parallel=4,
        threads_http=4,
        ctx_size=2048,
        max_tokens=1024,
        tasks="math",
        math_start=0,
        math_end=4,
        n_samples=1,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        seed_base=42,
        reasoning_effort="low",
        port=18998,
    )

    with (
        patch.object(run_sprint, "_load_eval_benchmarks", return_value=fake_benches),
        patch.object(run_sprint, "_start_llama_server_v2", return_value=(fake_srv, tmp_path / "s.log")),
        patch.object(run_sprint, "_stop_llama_server"),
        patch.object(run_sprint, "_chat_one_full", side_effect=_fake_chat),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cmd_pooled_eval_v2(args)
        assert exc_info.value.code == 143

    ckpt = out_dir / "pooled_ckpt.jsonl"
    assert ckpt.exists()
    lines = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 2, f"Expected >=2 successful sibling futures preserved alongside ConnectionResetError, got {len(lines)}"


# ---------------------------------------------------------------------------
# 6. CLI Subcommands & Modal E20 Wiring Parity
# ---------------------------------------------------------------------------

def test_e20_modal_actions_and_cli_subcommand_parity() -> None:
    fn_specs: Dict[str, Dict[str, Any]] = {}

    class _FakeImage:
        @staticmethod
        def from_registry(*a, **k):
            return _FakeImage()

        def pip_install(self, *a, **k):
            return self

        def entrypoint(self, *a, **k):
            return self

        def env(self, *a, **k):
            return self

        def run_commands(self, *a, **k):
            return self

    class _FakeApp:
        def __init__(self, *a, **k):
            pass

        def function(self, **kwargs):
            def _dec(fn):
                fn_specs[fn.__name__] = kwargs
                fn.remote = fn
                return fn

            return _dec

        def local_entrypoint(self):
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(
        Image=_FakeImage,
        App=_FakeApp,
        Volume=types.SimpleNamespace(from_name=lambda *a, **k: object()),
    )
    ms_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sprint.py"
    spec = importlib.util.spec_from_file_location("modal_sprint_e20_test", ms_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal}):
        spec.loader.exec_module(mod)

    # Verify exact server-side resource limits, timeouts, and retries=0
    assert fn_specs["sprint_e20_canary_h200"]["gpu"] == "H200"
    assert fn_specs["sprint_e20_canary_h200"]["cpu"] == 2.0
    assert fn_specs["sprint_e20_canary_h200"]["memory"] == 32768
    assert fn_specs["sprint_e20_canary_h200"]["timeout"] == 840
    assert fn_specs["sprint_e20_canary_h200"]["retries"] == 0

    assert fn_specs["sprint_e20_onpolicy_prep_h200"]["cpu"] == 4.0
    assert fn_specs["sprint_e20_onpolicy_prep_h200"]["memory"] == 49152
    assert fn_specs["sprint_e20_onpolicy_prep_h200"]["timeout"] == 1020
    assert fn_specs["sprint_e20_onpolicy_prep_h200"]["retries"] == 0

    assert fn_specs["sprint_e20_stage2_h200"]["timeout"] == 1320
    assert fn_specs["sprint_e20_stage2_h200"]["retries"] == 0

    assert fn_specs["sprint_e20_stage3_h200"]["timeout"] == 3120
    assert fn_specs["sprint_e20_stage3_h200"]["retries"] == 0

    assert fn_specs["sprint_e20_stage23_h200"]["timeout"] == 3600
    assert fn_specs["sprint_e20_stage23_h200"]["retries"] == 0

    assert fn_specs["sprint_pooled_eval_v2_h200"]["timeout"] == 2700
    assert fn_specs["sprint_pooled_eval_v2_h200"]["retries"] == 0

    recorded: List[Dict[str, Any]] = []
    recorded_steps: List[Dict[str, Any]] = []
    mod._exec_bounded = lambda job, b64, cmd, work_s, hw_label, omp_threads=4: (
        recorded.append({"cmd": cmd, "work_s": work_s, "hw": hw_label}) or {"status": "ok"}
    )
    mod._exec_bounded_steps = lambda job, b64, steps_cmds, work_s, hw_label, omp_threads=4: (
        recorded_steps.append({"steps": steps_cmds, "work_s": work_s, "hw": hw_label}) or {"status": "ok"}
    )

    mod.main(action="e20_canary_h200", job="e20_can")
    assert recorded[-1]["work_s"] == 720
    assert "e20-canary" in recorded[-1]["cmd"] and "--ctx-size 3584" in recorded[-1]["cmd"]

    # Sentinel override check: explicit ctx_size=10240 / parallel=64 must NEVER be overridden!
    mod.main(action="e20_canary_h200", job="e20_can_ovr", ctx_size=10240, parallel=64)
    assert "--ctx-size 10240" in recorded[-1]["cmd"] and "--parallel 64" in recorded[-1]["cmd"]

    mod.main(action="e20_onpolicy_prep_h200", job="e20_op", student_gguf="e19_stage23_v1/stage2_s1a/s1a.gguf")
    assert recorded[-1]["work_s"] == 900
    assert "e20-onpolicy-prep" in recorded[-1]["cmd"] and "--cpu-dir '/results/e19_prep_v3_cpu_v2'" in recorded[-1]["cmd"]

    mod.main(action="e20_stage2_h200", job="e20_s2", prep_dir="e19_prep_v3_gpu", plan="s2_zeronope")
    assert recorded[-1]["work_s"] == 1050
    assert "e20-surgical-s2" in recorded[-1]["cmd"] and "--plan 's2_zeronope'" in recorded[-1]["cmd"]

    mod.main(
        action="e20_stage3_h200", job="e20_s3", prep_dir="e19_prep_v3_gpu",
        s1a_gguf="e20_s2/s2.gguf", onpolicy_dir="e20_op", skip_polyak=True,
    )
    assert recorded[-1]["work_s"] == 2850
    assert "e20-tail-opkl" in recorded[-1]["cmd"] and "--onpolicy-dir '/results/e20_op'" in recorded[-1]["cmd"]
    assert "--steps 120" in recorded[-1]["cmd"] and "--eval-every 30" in recorded[-1]["cmd"]
    assert "--skip-polyak" in recorded[-1]["cmd"]

    mod.main(action="e20_stage23_h200", job="e20_s23", prep_dir="e19_prep_v3_gpu", onpolicy_dir="e20_op")
    assert recorded_steps[-1]["work_s"] == 3420
    assert len(recorded_steps[-1]["steps"]) == 2
    assert "e20-surgical-s2" in recorded_steps[-1]["steps"][0][1]
    assert "e20-tail-opkl" in recorded_steps[-1]["steps"][1][1]
    assert "--work-s 2880" in recorded_steps[-1]["steps"][1][1]

    mod.main(action="pooled_eval_v2_full_h200", job="e20_eval", gguf="/results/x.gguf", parallel=64, top_k=20)
    assert recorded[-1]["work_s"] == 2460
    assert "--parallel 64" in recorded[-1]["cmd"] and "--top-k 20" in recorded[-1]["cmd"]

    # E19 regression check: beta_tail defaults to 0.50 (never None!)
    mod.sprint_e19_stage3_h200("e19_s3", "b64", "prep", "s1a.gguf")
    assert "--beta-tail 0.5" in recorded[-1]["cmd"]

    # Verify run_sprint CLI parses every Modal-generated run_sprint command cleanly!
    for rec in recorded:
        toks = shlex.split(rec["cmd"].replace("$OUT", "/results/out"))
        if toks[:3] == ["python", "-m", "nagi_quant.run_sprint"]:
            parsed_ns: List[argparse.Namespace] = []
            with (
                patch.object(sys, "argv", ["run_sprint"] + toks[3:]),
                patch("nagi_quant.e20_pipeline.cmd_e20_canary", side_effect=lambda a: parsed_ns.append(a)),
                patch("nagi_quant.e20_pipeline.cmd_e20_onpolicy_prep", side_effect=lambda a: parsed_ns.append(a)),
                patch("nagi_quant.e20_core.cmd_e20_tail_opkl", side_effect=lambda a: parsed_ns.append(a)),
                patch.object(run_sprint, "cmd_e19_tail_opkl", side_effect=lambda a: parsed_ns.append(a)),
                patch.object(run_sprint, "cmd_pooled_eval_v2", side_effect=lambda a: parsed_ns.append(a)),
            ):
                run_sprint.main()
            assert len(parsed_ns) == 1
