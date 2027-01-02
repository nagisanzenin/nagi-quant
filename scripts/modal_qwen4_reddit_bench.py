"""Detached, Server-Bounded Modal Orchestrator for Qwen4-35B-A3B Reddit Benchmark Pack.

Stages (reusing exact cached `gpu_image` from `modal_e27_promo_bench.py` -> 0s image rebuild):
- `ppl_ista_c4`  (H200 4c/64G, work_s=660,  timeout_s=900):  WT2+C4 on ISTA GSQ-RCO (IQ2_S, IQ3_XXS) + missing C4 on Nagi/Unsloth tiers.
- `bf16_full`    (H200 4c/96G, work_s=1320, timeout_s=1560): Stream BF16-00003-of-00003.gguf to /tmp once -> BF16 WT2+C4 -> BF16 IFEval 541 + EvalPlus n=1.
- `dual_gen_iq2` (H200 4c/64G, work_s=1020, timeout_s=1200): Dual-packed H200 (for resuming IQ2_XXS IFEval to 541/541).
- `dual_gen_tier`(H200 4c/64G, work_s=1380, timeout_s=1560): Dual-packed H200 (for Q2_K_XL / IQ4_XS v2 IFEval 541 + EvalPlus n=1).

Writes exact JSONL & summary schema consumed by `scripts/modal_e27_promo_bench.py --stage cpu_grade`.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "nagi-qwen4-reddit-bench"
VOLUME_NAME = "unilut3-results"

CACHE_DIR = "/results/cache/qwen4_35b"
PROMPTS_DIR = "/results/cache/qwen4_35b/e27_promo_prompts"
WT2_CORPUS = "/results/cache/qwen4_35b/eval_corpora/wikitext2_test.txt"
C4_CORPUS = "/results/cache/qwen4_35b/eval_corpora/c4_val.txt"
SHARED_Q4_PLE = f"{CACHE_DIR}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SHARED_Q8_PLE = f"{CACHE_DIR}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"

BUNDLE_ITEMS = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/crown5_eval.py",
]

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\+/-\s*([0-9]+(?:\.[0-9]+)?)")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def _build_bundle(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            p = root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing bundle file: {p}")
            tf.add(str(p), arcname=rel)
    return buf.getvalue()


def _extract_bundle(bundle_b64: str) -> Path:
    work = Path("/tmp/nagi_reddit_bench_src")
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(bundle_b64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=str(work))
    src_dir = str(work / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return work


def _stage_split_2shard(stage_dir: Path, shard1: Path, shard2: Path) -> Path:
    if not shard1.exists():
        raise FileNotFoundError(f"Missing shard1: {shard1}")
    if not shard2.exists():
        raise FileNotFoundError(f"Missing shard2: {shard2}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    m = re.match(r"^(.*)-00001-of-00002\.gguf$", shard1.name)
    if not m:
        raise ValueError(f"Expected *-00001-of-00002.gguf, got {shard1.name}")
    stem = m.group(1)
    st1 = stage_dir / f"{stem}-00001-of-00002.gguf"
    st2 = stage_dir / f"{stem}-00002-of-00002.gguf"
    os.symlink(os.path.abspath(str(shard1)), str(st1))
    os.symlink(os.path.abspath(str(shard2)), str(st2))
    return st1


def _run_perplexity(
    staged_shard1: Path,
    corpus_path: Path,
    log_path: Path,
    rem_s: float,
    extra_args: Sequence[str] = (),
) -> Dict[str, Any]:
    ppl_bin = shutil.which("llama-perplexity") or "/app/llama-perplexity"
    if rem_s <= 40.0:
        raise TimeoutError(f"Insufficient remaining budget ({rem_s:.1f}s) for llama-perplexity")
    cmd = [
        ppl_bin,
        "-m", str(staged_shard1),
        "-f", str(corpus_path),
        "-c", "512",
        "-ngl", "99",
        "-fa", "on",
        "-b", "512",
        *extra_args,
    ]
    print(f"[ppl] + {' '.join(cmd)} (rem={rem_s:.0f}s)", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=max(30.0, rem_s))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        raise TimeoutError(f"llama-perplexity timed out ({rem_s:.0f}s): {' '.join(cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity rc={proc.returncode}: {(out or '')[-1500:]}")
    m = None
    for m in _PPL_RE.finditer(out or ""):
        pass
    if m is None:
        raise RuntimeError(f"Could not parse PPL from output: {(out or '')[-1000:]}")
    return {
        "ppl": float(m.group(1)),
        "ppl_se": float(m.group(2)),
        "wall_s": round(time.time() - t0, 2),
        "corpus": str(corpus_path),
    }


def _suite_cfg(suite: str, n_samples: int, reasoning_effort: str = "low", top_k: int = 20) -> Dict[str, Any]:
    is_off = reasoning_effort.strip().lower() == "off"
    max_tok = 2048 if is_off else 4096
    if n_samples <= 1:
        temp, top_p, eff_top_k = 0.0, 1.0, 1
    else:
        temp, top_p, eff_top_k = 0.6, 0.95, int(top_k)
    return {
        "suite": suite,
        "n_samples": max(1, int(n_samples)),
        "temperature": temp,
        "top_p": top_p,
        "top_k": eff_top_k,
        "max_tokens": max_tok,
    }


def _start_llama_server(
    staged_shard1: Path,
    port: int,
    parallel: int,
    total_ctx: int,
    template_kwargs: Dict[str, Any],
    log_path: Path,
    extra_args: Sequence[str] = (),
) -> subprocess.Popen:
    srv_bin = shutil.which("llama-server") or "/app/llama-server"
    cmd = [
        srv_bin,
        "-m", str(staged_shard1),
        "-ngl", "99",
        "-fa", "on",
        "--jinja",
        "--chat-template-kwargs", json.dumps(template_kwargs),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "-np", str(int(parallel)),
        "-c", str(int(total_ctx)),
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--threads-http", "16",
        "-b", "4096",
        "-ub", "2048",
        *extra_args,
    ]
    print(f"[srv:port={port}] + {' '.join(cmd)}", flush=True)
    lf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
    proc._log_file = lf  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


def _wait_healthy(proc: subprocess.Popen, port: int, timeout_s: float = 300.0) -> float:
    t0 = time.time()
    log_path: Path = getattr(proc, "_log_path")
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            lf: Optional[BinaryIO] = getattr(proc, "_log_file", None)
            if lf:
                try:
                    lf.flush()
                except Exception:
                    pass
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server port={port} exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if int(r.status) == 200:
                    dt = round(time.time() - t0, 2)
                    print(f"[srv:port={port}] Healthy in {dt}s", flush=True)
                    return dt
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server port={port} not healthy in {timeout_s}s")


def _stop_server(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        except OSError:
            pass
    lf: Optional[BinaryIO] = getattr(proc, "_log_file", None)
    if lf:
        try:
            lf.close()
        except Exception:
            pass


def _chat_one(
    port: int,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    req_timeout: float,
    detect_loop_fn: Any,
    has_leak_fn: Any,
) -> Dict[str, Any]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
        "cache_prompt": False,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=max(30.0, min(600.0, float(req_timeout))))
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if int(resp.status) != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")
        data = json.loads(body)
    finally:
        conn.close()
    ch = data["choices"][0]
    msg = ch["message"]
    usage = data.get("usage") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    finish = str(ch.get("finish_reason") or "")
    looped, loop_kind = detect_loop_fn(content + "\n" + reasoning)
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "loop": bool(looped),
        "loop_kind": str(loop_kind),
        "harmony_leak": bool(has_leak_fn(content)),
    }


def _drive_suites(
    *,
    model_label: str,
    port: int,
    out_model_dir: Path,
    prior_model_dirs: Sequence[Path],
    suite_items_map: Mapping[str, List[Dict[str, Any]]],
    suite_cfgs: Mapping[str, Dict[str, Any]],
    parallel: int,
    seed_base: int,
    deadline_ts: float,
    stop_flag: threading.Event,
    vol_obj: Any = None,
) -> Dict[str, Any]:
    from nagi_quant import crown5_eval as c5

    out_model_dir.mkdir(parents=True, exist_ok=True)
    suite_stats: Dict[str, Any] = {}

    for suite, items in suite_items_map.items():
        if stop_flag.is_set() or time.time() >= deadline_ts:
            suite_stats[suite] = {"suite": suite, "status": "skipped_deadline"}
            continue
        cfg = suite_cfgs[suite]
        n_samples = int(cfg["n_samples"])
        out_jsonl = out_model_dir / f"{suite}_gens.jsonl"

        done_rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for pdir in prior_model_dirs:
            for row in _iter_jsonl(pdir / f"{suite}_gens.jsonl"):
                if row.get("error") is None:
                    done_rows[(str(row["task_id"]), int(row["sample_idx"]))] = row
        if done_rows and not out_jsonl.exists():
            with out_jsonl.open("w", encoding="utf-8") as fs:
                for key in sorted(done_rows):
                    fs.write(json.dumps(done_rows[key], ensure_ascii=False) + "\n")
                fs.flush()
                os.fsync(fs.fileno())

        jobs: List[Tuple[Dict[str, Any], int, int]] = []
        for item in items:
            for si in range(n_samples):
                if (str(item["task_id"]), si) not in done_rows:
                    jobs.append((item, si, int(seed_base) + si))
        jobs.sort(key=lambda x: (-len(str(x[0]["prompt"])), str(x[0]["task_id"]), x[1]))

        total_target = len(items) * n_samples
        resumed_cnt = len(done_rows)
        print(
            f"[gen:{model_label}:{suite}] target={total_target}, resumed={resumed_cnt}, pending={len(jobs)} "
            f"(n={n_samples}, temp={cfg['temperature']}, max_tok={cfg['max_tokens']})",
            flush=True,
        )
        if not jobs:
            suite_stats[suite] = {
                "suite": suite, "completed": total_target, "total": total_target,
                "resumed": resumed_cnt, "written_this_run": 0, "errors": 0,
                "loops": 0, "completion_tokens": 0, "elapsed_s": 0.0, "status": "complete",
            }
            continue

        q: queue.Queue = queue.Queue()
        for jb in jobs:
            q.put(jb)

        lock = threading.Lock()
        st = {"written": 0, "ok_written": 0, "errors": 0, "loops": 0, "truncations": 0, "tot_comp_tok": 0, "last_flush": time.time()}
        t_s = time.time()
        f = out_jsonl.open("a", encoding="utf-8")

        def _worker() -> None:
            while not stop_flag.is_set() and time.time() < deadline_ts:
                try:
                    item, si, req_seed = q.get_nowait()
                except queue.Empty:
                    return
                t_req = time.time()
                last_err: Optional[str] = None
                rec: Optional[Dict[str, Any]] = None
                for _attempt in range(2):
                    rem = deadline_ts - time.time()
                    if stop_flag.is_set() or rem <= 5.0:
                        return
                    try:
                        res = _chat_one(
                            port=port,
                            prompt=str(item["prompt"]),
                            max_tokens=int(cfg["max_tokens"]),
                            temperature=float(cfg["temperature"]),
                            top_p=float(cfg["top_p"]),
                            top_k=int(cfg["top_k"]),
                            seed=req_seed,
                            req_timeout=min(600.0, rem),
                            detect_loop_fn=c5.detect_repetition_loop,
                            has_leak_fn=c5.has_harmony_leak,
                        )
                        rec = {
                            "model_label": model_label, "suite": suite,
                            "task_id": str(item["task_id"]), "sample_idx": si,
                            "seed": req_seed, "elapsed_s": round(time.time() - t_req, 2),
                            "error": None, **res,
                        }
                        break
                    except Exception as exc:
                        last_err = str(exc)
                        if "timed out" in last_err.lower() or stop_flag.is_set() or time.time() >= deadline_ts:
                            break
                        time.sleep(1.0)
                if rec is None:
                    rec = {
                        "model_label": model_label, "suite": suite,
                        "task_id": str(item["task_id"]), "sample_idx": si,
                        "seed": req_seed, "elapsed_s": round(time.time() - t_req, 2),
                        "error": last_err or "aborted", "content": "", "reasoning_content": "",
                        "finish_reason": "error", "prompt_tokens": 0, "completion_tokens": 0,
                        "loop": False, "loop_kind": "", "harmony_leak": False,
                    }
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    st["written"] += 1
                    if rec["error"] is None:
                        st["ok_written"] += 1
                    else:
                        st["errors"] += 1
                    if rec["loop"]:
                        st["loops"] += 1
                    if rec.get("finish_reason") == "length":
                        st["truncations"] += 1
                    st["tot_comp_tok"] += int(rec["completion_tokens"])
                    now = time.time()
                    if st["written"] % 8 == 0 or (now - st["last_flush"]) >= 15.0 or st["written"] == len(jobs):
                        f.flush()
                        os.fsync(f.fileno())
                        st["last_flush"] = now
                        if st["written"] % 48 == 0 or st["written"] == len(jobs):
                            dt = max(1e-3, now - t_s)
                            rate = st["tot_comp_tok"] / dt
                            print(
                                f"[gen:{model_label}:{suite}] {resumed_cnt + st['ok_written']}/{total_target} "
                                f"({rate:.0f} tok/s, errs={st['errors']}, loops={st['loops']}, dt={dt:.0f}s)",
                                flush=True,
                            )

        n_workers = min(int(parallel), len(jobs))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for fut in as_completed([pool.submit(_worker) for _ in range(n_workers)]):
                fut.result()
        f.flush()
        os.fsync(f.fileno())
        f.close()
        if vol_obj is not None:
            try:
                vol_obj.commit()
            except Exception:
                pass

        final_done = resumed_cnt + st["ok_written"]
        suite_stats[suite] = {
            "suite": suite, "completed": final_done, "total": total_target,
            "resumed": resumed_cnt, "written_this_run": st["written"],
            "ok_written_this_run": st["ok_written"], "errors": st["errors"],
            "loops": st["loops"], "truncations": st["truncations"],
            "completion_tokens": st["tot_comp_tok"],
            "zero_loop_rate": round(1.0 - (st["loops"] / max(1, st["ok_written"])), 6),
            "elapsed_s": round(time.time() - t_s, 2),
            "status": "complete" if final_done >= total_target else "partial",
        }

    return {
        "model_label": model_label,
        "port": int(port),
        "out_dir": str(out_model_dir),
        "suites": suite_stats,
        "all_complete": all(v.get("status") == "complete" for v in suite_stats.values()),
    }


def _impl_dual_gen_core(
    *,
    out_dir: Path,
    pair_name: str,
    model_a_label: str,
    model_a_shard1: str,
    model_a_shard2: str,
    model_b_label: str,
    model_b_shard1: str,
    model_b_shard2: str,
    suites: Sequence[str],
    evalplus_n: int,
    ifeval_n: int,
    parallel: int,
    slot_ctx: int,
    resume_job: str,
    seed_base: int,
    deadline_ts: float,
    vol_obj: Any = None,
) -> Dict[str, Any]:
    t0 = time.time()
    stop_flag = threading.Event()
    prev_sig = signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.set())
    stage_a = Path("/tmp/rb_dual_a")
    stage_b = Path("/tmp/rb_dual_b")
    proc_a: Optional[subprocess.Popen] = None
    proc_b: Optional[subprocess.Popen] = None
    try:
        suite_items_map: Dict[str, List[Dict[str, Any]]] = {}
        suite_cfgs: Dict[str, Dict[str, Any]] = {}
        for s in suites:
            pfile = Path(PROMPTS_DIR) / f"{s}.jsonl"
            suite_items_map[s] = list(_iter_jsonl(pfile))
            n_s = ifeval_n if s == "ifeval" else evalplus_n
            suite_cfgs[s] = _suite_cfg(s, n_samples=n_s, reasoning_effort="low")

        st_a = _stage_split_2shard(stage_a, Path(model_a_shard1), Path(model_a_shard2))
        st_b = _stage_split_2shard(stage_b, Path(model_b_shard1), Path(model_b_shard2))
        tpl_kw = {"reasoning_effort": "low"}
        total_ctx = int(parallel) * int(slot_ctx)

        proc_a = _start_llama_server(st_a, 8081, parallel, total_ctx, tpl_kw, out_dir / f"srv_{model_a_label}.log")
        proc_b = _start_llama_server(st_b, 8082, parallel, total_ctx, tpl_kw, out_dir / f"srv_{model_b_label}.log")
        with ThreadPoolExecutor(max_workers=2) as bp:
            fa = bp.submit(_wait_healthy, proc_a, 8081, 300.0)
            fb = bp.submit(_wait_healthy, proc_b, 8082, 300.0)
            boot_a, boot_b = fa.result(), fb.result()

        resume_list = [Path(f"/results/{r.strip()}") for r in resume_job.split(",") if r.strip()]
        prior_a = [r / model_a_label for r in resume_list]
        prior_b = [r / model_b_label for r in resume_list]

        with ThreadPoolExecutor(max_workers=2) as dp:
            fa = dp.submit(
                _drive_suites,
                model_label=model_a_label, port=8081, out_model_dir=out_dir / model_a_label,
                prior_model_dirs=prior_a, suite_items_map=suite_items_map, suite_cfgs=suite_cfgs,
                parallel=parallel, seed_base=seed_base, deadline_ts=deadline_ts, stop_flag=stop_flag, vol_obj=vol_obj,
            )
            fb = dp.submit(
                _drive_suites,
                model_label=model_b_label, port=8082, out_model_dir=out_dir / model_b_label,
                prior_model_dirs=prior_b, suite_items_map=suite_items_map, suite_cfgs=suite_cfgs,
                parallel=parallel, seed_base=seed_base, deadline_ts=deadline_ts, stop_flag=stop_flag, vol_obj=vol_obj,
            )
            res_a, res_b = fa.result(), fb.result()

        both_ok = bool(res_a["all_complete"] and res_b["all_complete"])
        summary = {
            "status": "ok" if both_ok else "partial_deadline",
            "pair_name": pair_name,
            "reasoning_effort": "low",
            "seed_base": int(seed_base),
            "boot_s": {"model_a": boot_a, "model_b": boot_b},
            "models": {
                "model_a": {"label": model_a_label, "shard1": model_a_shard1, "shard2": model_a_shard2, "result": res_a},
                "model_b": {"label": model_b_label, "shard1": model_b_shard1, "shard2": model_b_shard2, "result": res_b},
            },
            "wall_s": round(time.time() - t0, 2),
        }
        _write_json_atomic(out_dir / "dual_gen_summary.json", summary)
        return summary
    finally:
        signal.signal(signal.SIGTERM, prev_sig)
        _stop_server(proc_a)
        _stop_server(proc_b)
        shutil.rmtree(stage_a, ignore_errors=True)
        shutil.rmtree(stage_b, ignore_errors=True)


# ---------------------------------------------------------------------------
# Modal App & Exact Cached `gpu_image` (byte-for-byte match -> 0s rebuild!)
# ---------------------------------------------------------------------------
import modal  # type: ignore

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

gpu_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.11")
    .entrypoint([])
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.51,<5.0",
        "huggingface_hub>=0.27.0",
        "hf_transfer>=0.1.9",
        "datasets>=3.0.0",
        "sentencepiece",
        "protobuf",
        "gguf",
        "jsonschema>=4.20",
        "numpy<2.5",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .run_commands(
        "mkdir -p /opt/llama_scripts && (test -f /app/convert_hf_to_gguf.py || curl -fsSL https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py -o /opt/llama_scripts/convert_hf_to_gguf.py)"
    )
)

_HF_SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


def _finalize(out: Path, t0: float, hw: str, work_s: int, status: Dict[str, Any]) -> None:
    dt = round(time.time() - t0, 2)
    _write_json_atomic(out / "compute.json", {"wall_s": dt, "hardware": hw, "work_s": int(work_s)})
    _write_json_atomic(out / "status.json", status)
    vol.commit()


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=4.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=900,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def run_ppl_ista_c4(job: str) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    deadline_ts = t0 + 780.0
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"

    targets: List[Tuple[str, str, str, Tuple[str, ...]]] = [
        ("ista_gsq_rco_iq2_s", f"{CACHE_DIR}/ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", SHARED_Q8_PLE, ("wt2", "c4")),
        ("ista_gsq_rco_iq3_xxs", f"{CACHE_DIR}/ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", SHARED_Q8_PLE, ("wt2", "c4")),
        ("nagi_e27_iq2_xxs", "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf", SHARED_Q4_PLE, ("c4",)),
        ("unsloth_ud_iq2_xxs", f"{CACHE_DIR}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", SHARED_Q4_PLE, ("c4",)),
        ("nagi_e27_q2_k_xl", "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf", SHARED_Q4_PLE, ("c4",)),
        ("unsloth_ud_q2_k_xl", f"{CACHE_DIR}/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", SHARED_Q4_PLE, ("c4",)),
        ("unsloth_ud_iq4_xs", f"{CACHE_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", SHARED_Q4_PLE, ("c4",)),
    ]

    results: Dict[str, Any] = {}
    status: Dict[str, Any] = {"status": "ok", "results": results}
    try:
        for label, s1, s2, corpora in targets:
            sdir = Path(tempfile.mkdtemp(prefix=f"rb_ppl_{label}_"))
            try:
                staged = _stage_split_2shard(sdir, Path(s1), Path(s2))
                entry: Dict[str, Any] = {
                    "shard1": s1,
                    "shard1_bytes": int(Path(s1).stat().st_size),
                    "shard2": s2,
                    "shard2_bytes": int(Path(s2).stat().st_size),
                }
                for ck in corpora:
                    cpath = Path(WT2_CORPUS if ck == "wt2" else C4_CORPUS)
                    rem = deadline_ts - time.time()
                    entry[ck] = _run_perplexity(staged, cpath, out / "logs" / f"ppl_{label}_{ck}.log", rem)
                    print(f"[ppl_ista_c4] {label} {ck}: {entry[ck]['ppl']:.4f} +/- {entry[ck]['ppl_se']:.5f} ({entry[ck]['wall_s']}s)", flush=True)
                results[label] = entry
                _write_json_atomic(out / "ppl_ista_c4_summary.json", {"status": "running", "results": results, "wall_s": round(time.time() - t0, 2)})
                vol.commit()
            finally:
                shutil.rmtree(sdir, ignore_errors=True)
        status = {"status": "ok", "results": results, "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "ppl_ista_c4_summary.json", status)
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "results": results, "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "ppl_ista_c4_summary.json", status)
        raise
    finally:
        _finalize(out, t0, "H200-4c-64G-rb-ppl-ista-c4", 660, status)
    return status


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=4.0,
    memory=98304,
    volumes={"/results": vol},
    secrets=_HF_SECRETS,
    timeout=1560,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def run_bf16_full(job: str, bundle_b64: str) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    deadline_ts = t0 + 1380.0

    # Set BEFORE importing huggingface_hub to prevent Modal Xet hangs and maximize download throughput
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"

    stop_flag = threading.Event()
    prev_sig = signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.set())
    stage_dir = Path("/tmp/bf16_stage")
    dl_dir = Path("/tmp/bf16_dl")
    proc: Optional[subprocess.Popen] = None
    status: Dict[str, Any] = {"status": "ok"}

    try:
        _extract_bundle(bundle_b64)
        du = shutil.disk_usage("/tmp")
        print(f"[bf16_full] /tmp free = {du.free / (1024**3):.1f} GiB", flush=True)

        # 1. Stream BF16 shard 3 (40.96 GB) into /tmp once & symlink cached shards 1-2
        from huggingface_hub import hf_hub_download  # type: ignore

        t_dl = time.time()
        dl_dir.mkdir(parents=True, exist_ok=True)
        s3_path = Path(hf_hub_download(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
            local_dir=str(dl_dir),
            token=os.environ.get("HF_TOKEN") or None,
        ))
        dl_s = round(time.time() - t_dl, 2)
        print(f"[bf16_full] Downloaded BF16 shard-3 ({s3_path.stat().st_size / 1e9:.2f} GB) in {dl_s}s", flush=True)

        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        s1_src = Path(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf")
        s2_src = Path(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf")
        st1 = stage_dir / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        st2 = stage_dir / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
        st3 = stage_dir / "Qwen4-35B-A3B-BF16-00003-of-00003.gguf"
        os.symlink(str(s1_src), str(st1))
        os.symlink(str(s2_src), str(st2))
        os.symlink(str(s3_path), str(st3))

        # 2. BF16 WT2 (580ch) & C4 (250ch) PPL
        wt2_res = _run_perplexity(st1, Path(WT2_CORPUS), out / "logs" / "ppl_bf16_wt2.log", deadline_ts - time.time())
        print(f"[bf16_full] BF16 WT2 = {wt2_res['ppl']:.4f} +/- {wt2_res['ppl_se']:.5f} ({wt2_res['wall_s']}s)", flush=True)
        c4_res = _run_perplexity(st1, Path(C4_CORPUS), out / "logs" / "ppl_bf16_c4.log", deadline_ts - time.time())
        print(f"[bf16_full] BF16 C4  = {c4_res['ppl']:.4f} +/- {c4_res['ppl_se']:.5f} ({c4_res['wall_s']}s)", flush=True)
        ppl_summary = {
            "model": "bf16_ref",
            "download_s": dl_s,
            "total_bytes": int(s1_src.stat().st_size + s2_src.stat().st_size + s3_path.stat().st_size),
            "wt2": wt2_res,
            "c4": c4_res,
        }
        _write_json_atomic(out / "bf16_ppl_summary.json", ppl_summary)
        vol.commit()

        # 3. Single-server BF16 downstream (IFEval 541 n=1 + EvalPlus 542 n=1, identical prompts & greedy sampling)
        tpl_kw = {"reasoning_effort": "low"}
        par = 32
        total_ctx = par * 12288  # 393,216 tokens -> ~3.98 GiB Q8_0 KV + 1.88 GiB SSM -> fits 141 GiB H200 VRAM
        server_mode = "all_gpu_ngl99"
        try:
            proc = _start_llama_server(st1, 8081, par, total_ctx, tpl_kw, out / "logs" / "srv_bf16_gpu.log")
            boot_s = _wait_healthy(proc, 8081, 300.0)
        except Exception as exc:
            print(f"[bf16_full] all-GPU server boot failed ({exc}); falling back to PLE-on-CPU", flush=True)
            _stop_server(proc)
            server_mode = "ple_cpu_offload"
            proc = _start_llama_server(
                st1, 8081, par, total_ctx, tpl_kw, out / "logs" / "srv_bf16_ple_cpu.log",
                extra_args=("-ot", "per_layer_token_embd=CPU"),
            )
            boot_s = _wait_healthy(proc, 8081, 300.0)

        suite_items_map = {
            "ifeval": list(_iter_jsonl(Path(PROMPTS_DIR) / "ifeval.jsonl")),
            "evalplus": list(_iter_jsonl(Path(PROMPTS_DIR) / "evalplus.jsonl")),
        }
        suite_cfgs = {
            "ifeval": _suite_cfg("ifeval", n_samples=1, reasoning_effort="low"),
            "evalplus": _suite_cfg("evalplus", n_samples=1, reasoning_effort="low"),
        }
        gen_res = _drive_suites(
            model_label="bf16_ref",
            port=8081,
            out_model_dir=out / "bf16_ref",
            prior_model_dirs=[],
            suite_items_map=suite_items_map,
            suite_cfgs=suite_cfgs,
            parallel=par,
            seed_base=202627,
            deadline_ts=deadline_ts,
            stop_flag=stop_flag,
            vol_obj=vol,
        )
        status = {
            "status": "ok" if gen_res["all_complete"] else "partial_deadline",
            "server_mode": server_mode,
            "boot_s": boot_s,
            "ppl": ppl_summary,
            "gen": gen_res,
            "wall_s": round(time.time() - t0, 2),
        }
        _write_json_atomic(out / "bf16_full_summary.json", status)
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "bf16_full_summary.json", status)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sig)
        _stop_server(proc)
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        _finalize(out, t0, "H200-4c-96G-rb-bf16-full", 1320, status)
    return status


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=4.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=1200,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def run_dual_gen_iq2(
    job: str,
    bundle_b64: str,
    pair_name: str,
    model_a_label: str,
    model_a_shard1: str,
    model_b_label: str,
    model_b_shard1: str,
    suites: str = "ifeval",
    evalplus_n: int = 1,
    ifeval_n: int = 1,
    parallel: int = 48,
    slot_ctx: int = 12288,
    resume_job: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"
    status: Dict[str, Any] = {"status": "ok"}
    try:
        _extract_bundle(bundle_b64)
        slist = [s.strip() for s in suites.split(",") if s.strip()]
        status = _impl_dual_gen_core(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=SHARED_Q4_PLE,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=SHARED_Q4_PLE,
            suites=slist, evalplus_n=evalplus_n, ifeval_n=ifeval_n,
            parallel=parallel, slot_ctx=slot_ctx, resume_job=resume_job,
            seed_base=202627, deadline_ts=t0 + 1020.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-rb-dual-{pair_name}", 1020, status)
    return status


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=4.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=1230,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def run_dual_gen_tier(
    job: str,
    bundle_b64: str,
    pair_name: str,
    model_a_label: str,
    model_a_shard1: str,
    model_b_label: str,
    model_b_shard1: str,
    suites: str = "ifeval,evalplus",
    evalplus_n: int = 1,
    ifeval_n: int = 1,
    parallel: int = 32,
    slot_ctx: int = 12288,
    resume_job: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"
    status: Dict[str, Any] = {"status": "ok"}
    try:
        _extract_bundle(bundle_b64)
        slist = [s.strip() for s in suites.split(",") if s.strip()]
        status = _impl_dual_gen_core(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=SHARED_Q4_PLE,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=SHARED_Q4_PLE,
            suites=slist, evalplus_n=evalplus_n, ifeval_n=ifeval_n,
            parallel=parallel, slot_ctx=slot_ctx, resume_job=resume_job,
            seed_base=202627, deadline_ts=t0 + 1110.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-rb-dual-{pair_name}", 1050, status)
    return status


@app.local_entrypoint()
def main(
    stage: str = "ppl_ista_c4",
    job: str = "q4_rb_test",
    pair_name: str = "iq2_xxs_vs_unsloth",
    model_a_label: str = "",
    model_a_shard1: str = "",
    model_b_label: str = "",
    model_b_shard1: str = "",
    suites: str = "ifeval,evalplus",
    evalplus_n: int = 1,
    ifeval_n: int = 1,
    parallel: int = 48,
    slot_ctx: int = 12288,
    resume_job: str = "",
) -> None:
    if not _JOB_ID_RE.match(job):
        raise ValueError(f"Invalid --job {job!r}")
    if stage == "ppl_ista_c4":
        res = run_ppl_ista_c4.remote(job=job)
    elif stage == "bf16_full":
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        res = run_bf16_full.remote(job=job, bundle_b64=b64)
    elif stage == "dual_gen_iq2":
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        res = run_dual_gen_iq2.remote(
            job=job, bundle_b64=b64, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1,
            suites=suites, evalplus_n=evalplus_n, ifeval_n=ifeval_n,
            parallel=parallel, slot_ctx=slot_ctx, resume_job=resume_job,
        )
    elif stage == "dual_gen_tier":
        b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
        res = run_dual_gen_tier.remote(
            job=job, bundle_b64=b64, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1,
            suites=suites, evalplus_n=evalplus_n, ifeval_n=ifeval_n,
            parallel=parallel, slot_ctx=slot_ctx, resume_job=resume_job,
        )
    else:
        raise ValueError(f"Unknown --stage {stage!r}")
    print(json.dumps(res, indent=2), flush=True)
