"""Detached, Server-Bounded Modal Orchestrator for Qwen4-35B-A3B Full 36/36 Matrix (EvalPlus n=3 x 9 + IFEval 16K x 2 ISTA).

Reuses exact byte-for-byte cached `gpu_image` from `modal_e27_promo_bench.py` -> 0s image rebuild.
Stages:
- `dual_ep3_short` (H200 4c/64G, work_s=960,  timeout_s=1140): Resume IQ2_XXS n=2 -> n=3 EvalPlus.
- `dual_ep3_full`  (H200 4c/64G, work_s=2100, timeout_s=2340): Fresh dual-packed EvalPlus n=3 (Q2_K_XL, IQ4_XS v2, ISTA).
- `bf16_ep3`       (H200 4c/96G, work_s=1380, timeout_s=1620): Single-server BF16 EvalPlus n=3 (streams shard-3 to /tmp once).
- `dual_if16k`     (H200 4c/64G, work_s=1140, timeout_s=1320): Dual-packed ISTA Google IFEval at 16,384-token ceiling (0 truncations).

Writes exact JSONL & `dual_gen_summary.json` schema consumed by `scripts/modal_e27_promo_bench.py --stage cpu_grade`.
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
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "nagi-qwen4-36of36-n3"
VOLUME_NAME = "unilut3-results"

CACHE_DIR = "/results/cache/qwen4_35b"
PROMPTS_DIR = "/results/cache/qwen4_35b/e27_promo_prompts"
SHARED_Q4_PLE = f"{CACHE_DIR}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SHARED_Q8_PLE = f"{CACHE_DIR}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
BUNDLE_ITEMS = ["src/nagi_quant/__init__.py", "src/nagi_quant/crown5_eval.py"]
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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
            tf.add(str(root / rel), arcname=rel)
    return buf.getvalue()


def _extract_bundle(bundle_b64: str) -> None:
    work = Path("/tmp/nagi_36of36_src")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64.encode("ascii"))), mode="r:gz") as tf:
        tf.extractall(path=str(work))
    src = str(work / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _stage_2shard(stage_dir: Path, shard1: Path, shard2: Path) -> Path:
    if not shard1.exists():
        raise FileNotFoundError(f"Missing shard1: {shard1}")
    if not shard2.exists():
        raise FileNotFoundError(f"Missing shard2: {shard2}")
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    m = re.match(r"^(.*)-00001-of-00002\.gguf$", shard1.name)
    if not m:
        raise ValueError(f"Unexpected shard1 filename: {shard1.name}")
    stem = m.group(1)
    st1 = stage_dir / f"{stem}-00001-of-00002.gguf"
    st2 = stage_dir / f"{stem}-00002-of-00002.gguf"
    os.symlink(os.path.abspath(str(shard1)), str(st1))
    os.symlink(os.path.abspath(str(shard2)), str(st2))
    return st1


def _start_srv(staged_shard1: Path, port: int, parallel: int, total_ctx: int, log_path: Path, extra_args: Sequence[str] = ()) -> subprocess.Popen:
    srv = shutil.which("llama-server") or "/app/llama-server"
    cmd = [
        srv, "-m", str(staged_shard1), "-ngl", "99", "-fa", "on", "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": "low"}),
        "--host", "127.0.0.1", "--port", str(port),
        "-np", str(parallel), "-c", str(total_ctx),
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--threads-http", "16", "-b", "4096", "-ub", "2048", *extra_args,
    ]
    print(f"[srv:port={port}] + {' '.join(cmd)}", flush=True)
    lf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
    proc._log_file = lf  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


def _wait_healthy(proc: subprocess.Popen, port: int, timeout_s: float = 300.0) -> float:
    t0 = time.time()
    lp: Path = getattr(proc, "_log_path")
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = lp.read_text(encoding="utf-8", errors="replace")[-2500:] if lp.exists() else ""
            raise RuntimeError(f"llama-server port={port} exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if int(r.status) == 200:
                    dt = round(time.time() - t0, 2)
                    print(f"[srv:port={port}] Healthy in {dt}s", flush=True)
                    return dt
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server port={port} not healthy within {timeout_s}s")


def _stop_srv(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
    lf: Optional[BinaryIO] = getattr(proc, "_log_file", None)
    if lf:
        try:
            lf.close()
        except Exception:
            pass


def _chat_one(port: int, prompt: str, max_tokens: int, temp: float, top_p: float, top_k: int, seed: int, req_timeout: float, detect_loop_fn: Any, has_leak_fn: Any) -> Dict[str, Any]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temp),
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


def _drive_suite(
    *,
    model_label: str,
    port: int,
    out_model_dir: Path,
    prior_model_dirs: Sequence[Path],
    suite: str,
    items: List[Dict[str, Any]],
    n_samples: int,
    max_tokens: int,
    parallel: int,
    seed_base: int,
    req_timeout_cap: float,
    deadline_ts: float,
    stop_flag: threading.Event,
    vol_obj: Any = None,
) -> Dict[str, Any]:
    from nagi_quant import crown5_eval as c5

    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_model_dir / f"{suite}_gens.jsonl"
    temp, top_p, top_k = (0.0, 1.0, 1) if n_samples <= 1 else (0.6, 0.95, 20)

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
    print(f"[gen:{model_label}:{suite}] target={total_target}, resumed={resumed_cnt}, pending={len(jobs)} (n={n_samples}, max_tok={max_tokens})", flush=True)
    if not jobs:
        return {"suite": suite, "completed": total_target, "total": total_target, "resumed": resumed_cnt, "status": "complete"}

    q: queue.Queue = queue.Queue()
    for jb in jobs:
        q.put(jb)
    lock = threading.Lock()
    st = {"written": 0, "ok_written": 0, "errors": 0, "loops": 0, "truncs": 0, "tok": 0, "last_flush": time.time()}
    t_s = time.time()
    f = out_jsonl.open("a", encoding="utf-8")

    def _worker() -> None:
        while not stop_flag.is_set() and time.time() < deadline_ts:
            try:
                item, si, req_seed = q.get_nowait()
            except queue.Empty:
                return
            t_req = time.time()
            rem = deadline_ts - time.time()
            if rem <= 8.0:
                return
            rec: Optional[Dict[str, Any]] = None
            last_err: Optional[str] = None
            for _ in range(2):
                rem = deadline_ts - time.time()
                if stop_flag.is_set() or rem <= 8.0:
                    return
                try:
                    res = _chat_one(port, str(item["prompt"]), max_tokens, temp, top_p, top_k, req_seed, min(req_timeout_cap, rem), c5.detect_repetition_loop, c5.has_harmony_leak)
                    rec = {"model_label": model_label, "suite": suite, "task_id": str(item["task_id"]), "sample_idx": si, "seed": req_seed, "elapsed_s": round(time.time() - t_req, 2), "error": None, **res}
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if "timed out" in last_err.lower() or stop_flag.is_set() or time.time() >= deadline_ts:
                        break
                    time.sleep(1.0)
            if rec is None:
                rec = {
                    "model_label": model_label, "suite": suite, "task_id": str(item["task_id"]), "sample_idx": si,
                    "seed": req_seed, "elapsed_s": round(time.time() - t_req, 2), "error": last_err or "aborted",
                    "content": "", "reasoning_content": "", "finish_reason": "error",
                    "prompt_tokens": 0, "completion_tokens": 0, "loop": False, "loop_kind": "", "harmony_leak": False,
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
                    st["truncs"] += 1
                st["tok"] += int(rec["completion_tokens"])
                now = time.time()
                if st["written"] % 16 == 0 or (now - st["last_flush"]) >= 20.0 or st["written"] == len(jobs):
                    f.flush()
                    os.fsync(f.fileno())
                    st["last_flush"] = now
                    if st["written"] % 96 == 0 or st["written"] == len(jobs):
                        dt = max(1e-3, now - t_s)
                        print(f"[gen:{model_label}:{suite}] {resumed_cnt + st['ok_written']}/{total_target} ({st['tok']/dt:.0f} tok/s, errs={st['errors']}, loops={st['loops']}, trunc={st['truncs']}, dt={dt:.0f}s)", flush=True)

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
    return {
        "suite": suite, "completed": final_done, "total": total_target, "resumed": resumed_cnt,
        "written_this_run": st["written"], "ok_written_this_run": st["ok_written"],
        "errors": st["errors"], "loops": st["loops"], "truncations": st["truncs"],
        "completion_tokens": st["tok"], "elapsed_s": round(time.time() - t_s, 2),
        "status": "complete" if final_done >= total_target else "partial",
    }


def _impl_dual(
    *,
    out_dir: Path,
    pair_name: str,
    model_a_label: str,
    model_a_shard1: str,
    model_a_shard2: str,
    model_b_label: str,
    model_b_shard1: str,
    model_b_shard2: str,
    suite: str,
    n_samples: int,
    max_tokens: int,
    parallel: int,
    slot_ctx: int,
    req_timeout_cap: float,
    resume_job: str,
    deadline_ts: float,
    vol_obj: Any = None,
) -> Dict[str, Any]:
    t0 = time.time()
    stop_flag = threading.Event()
    prev_sig = signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.set())
    stage_a, stage_b = Path("/tmp/m36_a"), Path("/tmp/m36_b")
    proc_a: Optional[subprocess.Popen] = None
    proc_b: Optional[subprocess.Popen] = None
    try:
        items = list(_iter_jsonl(Path(PROMPTS_DIR) / f"{suite}.jsonl"))
        st_a = _stage_2shard(stage_a, Path(model_a_shard1), Path(model_a_shard2))
        st_b = _stage_2shard(stage_b, Path(model_b_shard1), Path(model_b_shard2))
        total_ctx = int(parallel) * int(slot_ctx)
        proc_a = _start_srv(st_a, 8081, parallel, total_ctx, out_dir / f"srv_{model_a_label}.log")
        proc_b = _start_srv(st_b, 8082, parallel, total_ctx, out_dir / f"srv_{model_b_label}.log")
        with ThreadPoolExecutor(max_workers=2) as bp:
            fa = bp.submit(_wait_healthy, proc_a, 8081, 300.0)
            fb = bp.submit(_wait_healthy, proc_b, 8082, 300.0)
            boot_a, boot_b = fa.result(), fb.result()

        rlist = [Path(f"/results/{r.strip()}") for r in resume_job.split(",") if r.strip()]
        with ThreadPoolExecutor(max_workers=2) as dp:
            fa = dp.submit(
                _drive_suite, model_label=model_a_label, port=8081, out_model_dir=out_dir / model_a_label,
                prior_model_dirs=[r / model_a_label for r in rlist], suite=suite, items=items,
                n_samples=n_samples, max_tokens=max_tokens, parallel=parallel, seed_base=202627,
                req_timeout_cap=req_timeout_cap, deadline_ts=deadline_ts, stop_flag=stop_flag, vol_obj=vol_obj,
            )
            fb = dp.submit(
                _drive_suite, model_label=model_b_label, port=8082, out_model_dir=out_dir / model_b_label,
                prior_model_dirs=[r / model_b_label for r in rlist], suite=suite, items=items,
                n_samples=n_samples, max_tokens=max_tokens, parallel=parallel, seed_base=202627,
                req_timeout_cap=req_timeout_cap, deadline_ts=deadline_ts, stop_flag=stop_flag, vol_obj=vol_obj,
            )
            res_a, res_b = fa.result(), fb.result()

        ok = res_a["status"] == "complete" and res_b["status"] == "complete"
        summary = {
            "status": "ok" if ok else "partial_deadline",
            "pair_name": pair_name,
            "suite": suite,
            "n_samples": n_samples,
            "max_tokens": max_tokens,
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
        _stop_srv(proc_a)
        _stop_srv(proc_b)
        shutil.rmtree(stage_a, ignore_errors=True)
        shutil.rmtree(stage_b, ignore_errors=True)


import modal  # type: ignore

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# EXACT byte-for-byte cached gpu_image -> 0s image rebuild!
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
    _write_json_atomic(out / "compute.json", {"wall_s": round(time.time() - t0, 2), "hardware": hw, "work_s": int(work_s)})
    _write_json_atomic(out / "status.json", status)
    vol.commit()


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=65536, volumes={"/results": vol},
    timeout=1140, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_dual_ep3_short(job: str, bundle_b64: str, pair_name: str, model_a_label: str, model_a_shard1: str, model_a_shard2: str, model_b_label: str, model_b_shard1: str, model_b_shard2: str, resume_job: str = "") -> Dict[str, Any]:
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
        status = _impl_dual(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=model_a_shard2,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=model_b_shard2,
            suite="evalplus", n_samples=3, max_tokens=4096, parallel=48, slot_ctx=8192,
            req_timeout_cap=480.0, resume_job=resume_job, deadline_ts=t0 + 1020.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-ep3-short-{pair_name}", 960, status)
    return status


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=65536, volumes={"/results": vol},
    timeout=2340, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_dual_ep3_full(job: str, bundle_b64: str, pair_name: str, model_a_label: str, model_a_shard1: str, model_a_shard2: str, model_b_label: str, model_b_shard1: str, model_b_shard2: str, resume_job: str = "") -> Dict[str, Any]:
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
        status = _impl_dual(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=model_a_shard2,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=model_b_shard2,
            suite="evalplus", n_samples=3, max_tokens=4096, parallel=48, slot_ctx=8192,
            req_timeout_cap=480.0, resume_job=resume_job, deadline_ts=t0 + 2220.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-ep3-full-{pair_name}", 2100, status)
    return status


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=65536, volumes={"/results": vol},
    timeout=1320, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_dual_if16k(job: str, bundle_b64: str, pair_name: str, model_a_label: str, model_a_shard1: str, model_a_shard2: str, model_b_label: str, model_b_shard1: str, model_b_shard2: str, resume_job: str = "") -> Dict[str, Any]:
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
        status = _impl_dual(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=model_a_shard2,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=model_b_shard2,
            suite="ifeval", n_samples=1, max_tokens=16384, parallel=24, slot_ctx=18432,
            req_timeout_cap=480.0, resume_job=resume_job, deadline_ts=t0 + 1200.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-if16k-{pair_name}", 1140, status)
    return status


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=65536, volumes={"/results": vol},
    timeout=420, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_dual_if16k_resume(job: str, bundle_b64: str, pair_name: str, model_a_label: str, model_a_shard1: str, model_a_shard2: str, model_b_label: str, model_b_shard1: str, model_b_shard2: str, resume_job: str = "") -> Dict[str, Any]:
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
        status = _impl_dual(
            out_dir=out, pair_name=pair_name,
            model_a_label=model_a_label, model_a_shard1=model_a_shard1, model_a_shard2=model_a_shard2,
            model_b_label=model_b_label, model_b_shard1=model_b_shard1, model_b_shard2=model_b_shard2,
            suite="ifeval", n_samples=1, max_tokens=16384, parallel=24, slot_ctx=18432,
            req_timeout_cap=240.0, resume_job=resume_job, deadline_ts=t0 + 365.0, vol_obj=vol,
        )
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        _finalize(out, t0, f"H200-4c-64G-if16k-res-{pair_name}", 300, status)
    return status


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=98304, volumes={"/results": vol}, secrets=_HF_SECRETS,
    timeout=1620, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_bf16_ep3(job: str, bundle_b64: str) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    deadline_ts = t0 + 1500.0
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"
    stop_flag = threading.Event()
    prev_sig = signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.set())
    dl_dir, stage_dir = Path("/tmp/bf16_ep3_dl"), Path("/tmp/bf16_ep3_stage")
    proc: Optional[subprocess.Popen] = None
    status: Dict[str, Any] = {"status": "ok"}
    try:
        _extract_bundle(bundle_b64)
        from huggingface_hub import hf_hub_download  # type: ignore

        t_dl = time.time()
        dl_dir.mkdir(parents=True, exist_ok=True)
        s3 = Path(hf_hub_download(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
            local_dir=str(dl_dir),
            token=os.environ.get("HF_TOKEN") or None,
        ))
        dl_s = round(time.time() - t_dl, 2)
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        st1 = stage_dir / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        os.symlink(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf", str(st1))
        os.symlink(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf", str(stage_dir / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf"))
        os.symlink(str(s3), str(stage_dir / "Qwen4-35B-A3B-BF16-00003-of-00003.gguf"))

        par = 32
        proc = _start_srv(st1, 8081, par, par * 8192, out / "srv_bf16_ep3.log")
        boot_s = _wait_healthy(proc, 8081, 300.0)
        items = list(_iter_jsonl(Path(PROMPTS_DIR) / "evalplus.jsonl"))
        res = _drive_suite(
            model_label="bf16_ref", port=8081, out_model_dir=out / "bf16_ref",
            prior_model_dirs=[], suite="evalplus", items=items,
            n_samples=3, max_tokens=4096, parallel=par, seed_base=202627,
            req_timeout_cap=480.0, deadline_ts=deadline_ts, stop_flag=stop_flag, vol_obj=vol,
        )
        status = {"status": "ok" if res["status"] == "complete" else "partial_deadline", "download_s": dl_s, "boot_s": boot_s, "result": res, "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "bf16_ep3_summary.json", status)
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sig)
        _stop_srv(proc)
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        _finalize(out, t0, "H200-4c-96G-bf16-ep3", 1380, status)
    return status


@app.local_entrypoint()
def main(
    stage: str = "dual_ep3_short",
    job: str = "q4_36_test",
    pair_name: str = "pair",
    model_a_label: str = "",
    model_a_shard1: str = "",
    model_a_shard2: str = SHARED_Q4_PLE,
    model_b_label: str = "",
    model_b_shard1: str = "",
    model_b_shard2: str = SHARED_Q4_PLE,
    resume_job: str = "",
) -> None:
    if not _JOB_ID_RE.match(job):
        raise ValueError(f"Invalid --job {job!r}")
    b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
    if stage == "dual_ep3_short":
        res = run_dual_ep3_short.remote(job, b64, pair_name, model_a_label, model_a_shard1, model_a_shard2, model_b_label, model_b_shard1, model_b_shard2, resume_job)
    elif stage == "dual_ep3_full":
        res = run_dual_ep3_full.remote(job, b64, pair_name, model_a_label, model_a_shard1, model_a_shard2, model_b_label, model_b_shard1, model_b_shard2, resume_job)
    elif stage == "dual_if16k":
        res = run_dual_if16k.remote(job, b64, pair_name, model_a_label, model_a_shard1, model_a_shard2, model_b_label, model_b_shard1, model_b_shard2, resume_job)
    elif stage == "dual_if16k_resume":
        res = run_dual_if16k_resume.remote(job, b64, pair_name, model_a_label, model_a_shard1, model_a_shard2, model_b_label, model_b_shard1, model_b_shard2, resume_job)
    elif stage == "bf16_ep3":
        res = run_bf16_ep3.remote(job, b64)
    else:
        raise ValueError(f"Unknown --stage {stage!r}")
    print(json.dumps(res, indent=2), flush=True)
