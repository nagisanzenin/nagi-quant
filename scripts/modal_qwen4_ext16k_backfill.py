"""Detached, Server-Bounded Modal Backfill for Zero-Truncation 541/541 Google IFEval (max_tokens=16384).

Re-runs ONLY prompts with `finish_reason == "length"` (truncated at 4096) or `error != None` / missing,
while strictly preserving all completed `finish_reason == "stop"` rows (including genuine `empty_stop`).
Reuses exact cached `gpu_image` & `cpu_image` (0s rebuild).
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
APP_NAME = "nagi-qwen4-ext16k-backfill"
VOLUME_NAME = "unilut3-results"

CACHE_DIR = "/results/cache/qwen4_35b"
PROMPTS_DIR = "/results/cache/qwen4_35b/e27_promo_prompts"
SHARED_Q4_PLE = f"{CACHE_DIR}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
BUNDLE_ITEMS = ["src/nagi_quant/__init__.py", "src/nagi_quant/crown5_eval.py"]

QUANT_SPECS: List[Tuple[str, str, str]] = [
    ("nagi_e27_iq2_xxs", "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ2_XXS-00001-of-00002.gguf", "/results/q4_rb_iq2xxs_if541_v1/nagi_e27_iq2_xxs/ifeval_gens.jsonl"),
    ("unsloth_ud_iq2_xxs", f"{CACHE_DIR}/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "/results/q4_rb_iq2xxs_if541_v1/unsloth_ud_iq2_xxs/ifeval_gens.jsonl"),
    ("nagi_e27_q2_k_xl", "/results/e27_compile40_multi_v2/ggufs/Qwen4-35B-A3B-Nagi-E27-Q2_K_XL-00001-of-00002.gguf", "/results/q4_rb_q2kxl_if_ep_v1/nagi_e27_q2_k_xl/ifeval_gens.jsonl"),
    ("unsloth_ud_q2_k_xl", f"{CACHE_DIR}/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", "/results/q4_rb_q2kxl_if_ep_v1/unsloth_ud_q2_k_xl/ifeval_gens.jsonl"),
    ("nagi_e27_iq4_xs_v2", "/results/qwen4_law36_v2_g1/ggufs/Qwen4-35B-A3B-Nagi-E27-IQ4_XS-00001-of-00002.gguf", "/results/q4_rb_iq4xs_v2_if_ep_v1/nagi_e27_iq4_xs_v2/ifeval_gens.jsonl"),
    ("unsloth_ud_iq4_xs", f"{CACHE_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "/results/q4_rb_iq4xs_v2_if_ep_v1/unsloth_ud_iq4_xs/ifeval_gens.jsonl"),
]

BF16_PRIOR_JSONL = "/results/q4_rb_bf16_full_v1/bf16_ref/ifeval_gens.jsonl"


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
    work = Path("/tmp/nagi_ext16k_src")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64.encode("ascii"))), mode="r:gz") as tf:
        tf.extractall(path=str(work))
    src = str(work / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _stage_2shard(stage_dir: Path, shard1: Path, shard2: Path) -> Path:
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    m = re.match(r"^(.*)-00001-of-00002\.gguf$", shard1.name)
    assert m, f"Unexpected shard1 name: {shard1.name}"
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
    print(f"[ext16k] + {' '.join(cmd)}", flush=True)
    lf = open(log_path, "wb")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
    p._log_file = lf  # type: ignore[attr-defined]
    p._log_path = log_path  # type: ignore[attr-defined]
    return p


def _wait_healthy(proc: subprocess.Popen, port: int, timeout_s: float = 300.0) -> float:
    t0 = time.time()
    lp: Path = getattr(proc, "_log_path")
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = lp.read_text(encoding="utf-8", errors="replace")[-2000:] if lp.exists() else ""
            raise RuntimeError(f"llama-server exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if int(r.status) == 200:
                    dt = round(time.time() - t0, 2)
                    print(f"[ext16k] Healthy in {dt}s", flush=True)
                    return dt
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Server not healthy in {timeout_s}s")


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


def _chat_16k(port: int, prompt: str, req_timeout: float, detect_loop_fn: Any, has_leak_fn: Any) -> Dict[str, Any]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16384,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 202627,
        "cache_prompt": False,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=max(30.0, min(900.0, float(req_timeout))))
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


def _backfill_one_model(
    *,
    model_label: str,
    staged_shard1: Path,
    prior_jsonl: Path,
    out_dir: Path,
    all_items: List[Dict[str, Any]],
    parallel: int,
    slot_ctx: int,
    deadline_ts: float,
    extra_srv_args: Sequence[str] = (),
) -> Dict[str, Any]:
    from nagi_quant import crown5_eval as c5

    # 1. Keep ONLY completed non-truncated rows (error is None AND finish_reason != "length")
    kept: Dict[str, Dict[str, Any]] = {}
    prior_trunc_tids: List[str] = []
    for row in _iter_jsonl(prior_jsonl):
        tid = str(row["task_id"])
        if row.get("error") is None:
            if row.get("finish_reason") == "length":
                prior_trunc_tids.append(tid)
            else:
                kept[tid] = row

    pending = [it for it in all_items if str(it["task_id"]) not in kept]
    pending.sort(key=lambda x: (-len(str(x["prompt"])), str(x["task_id"])))
    print(
        f"[ext16k:{model_label}] kept_stop={len(kept)}, prior_trunc={len(set(prior_trunc_tids))}, "
        f"pending_backfill={len(pending)} (target={len(all_items)})",
        flush=True,
    )

    out_model_dir = out_dir / model_label
    out_model_dir.mkdir(parents=True, exist_ok=True)
    proc: Optional[subprocess.Popen] = None
    new_rows: Dict[str, Dict[str, Any]] = {}
    err_rows: List[Dict[str, Any]] = []
    t0 = time.time()

    try:
        if pending:
            eff_par = min(int(parallel), len(pending))
            total_ctx = eff_par * int(slot_ctx)
            proc = _start_srv(staged_shard1, 8081, eff_par, total_ctx, out_dir / f"srv_{model_label}.log", extra_args=extra_srv_args)
            boot_s = _wait_healthy(proc, 8081, 300.0)

            q: queue.Queue = queue.Queue()
            for it in pending:
                q.put(it)
            lock = threading.Lock()

            def _worker() -> None:
                while time.time() < deadline_ts:
                    try:
                        it = q.get_nowait()
                    except queue.Empty:
                        return
                    tid = str(it["task_id"])
                    t_req = time.time()
                    rem = deadline_ts - time.time()
                    if rem <= 10.0:
                        return
                    try:
                        res = _chat_16k(8081, str(it["prompt"]), rem, c5.detect_repetition_loop, c5.has_harmony_leak)
                        rec = {
                            "model_label": model_label, "suite": "ifeval",
                            "task_id": tid, "sample_idx": 0, "seed": 202627,
                            "elapsed_s": round(time.time() - t_req, 2),
                            "error": None, "ceiling_extended_16k": True, **res,
                        }
                        with lock:
                            new_rows[tid] = rec
                    except Exception as exc:
                        rec = {
                            "model_label": model_label, "suite": "ifeval",
                            "task_id": tid, "sample_idx": 0, "seed": 202627,
                            "elapsed_s": round(time.time() - t_req, 2),
                            "error": str(exc), "ceiling_extended_16k": True,
                            "content": "", "reasoning_content": "", "finish_reason": "error",
                            "prompt_tokens": 0, "completion_tokens": 0,
                            "loop": False, "loop_kind": "", "harmony_leak": False,
                        }
                        with lock:
                            err_rows.append(rec)

            with ThreadPoolExecutor(max_workers=eff_par) as pool:
                for fut in as_completed([pool.submit(_worker) for _ in range(eff_par)]):
                    fut.result()
        else:
            boot_s = 0.0
    finally:
        _stop_srv(proc)

    merged: Dict[str, Dict[str, Any]] = {**kept, **new_rows}
    out_jsonl = out_model_dir / "ifeval_gens.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for tid in sorted(merged):
            f.write(json.dumps(merged[tid], ensure_ascii=False) + "\n")
        for er in err_rows:
            if str(er["task_id"]) not in merged:
                f.write(json.dumps(er, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

    rem_trunc = sum(1 for r in merged.values() if r.get("finish_reason") == "length")
    new_max_tok = max((int(r.get("completion_tokens", 0)) for r in new_rows.values()), default=0)
    loops_total = sum(1 for r in merged.values() if r.get("loop"))
    stat = {
        "model_label": model_label,
        "boot_s": boot_s,
        "wall_s": round(time.time() - t0, 2),
        "kept_stop": len(kept),
        "prior_trunc_rerun": len(set(prior_trunc_tids)),
        "pending_requested": len(pending),
        "backfilled_ok": len(new_rows),
        "backfill_errors": len(err_rows),
        "merged_ok_total": len(merged),
        "target_total": len(all_items),
        "remaining_truncations_at_16k": rem_trunc,
        "backfill_max_completion_tokens": new_max_tok,
        "loops_total": loops_total,
    }
    print(f"[ext16k:{model_label}] DONE: {stat}", flush=True)
    return stat


import modal  # type: ignore

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

# Exact byte-for-byte cached gpu_image -> 0s rebuild!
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
    timeout=900, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_quant6_ext16k(job: str, bundle_b64: str) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    deadline_ts = t0 + 820.0
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"
    results: Dict[str, Any] = {}
    status: Dict[str, Any] = {"status": "ok", "results": results}
    try:
        _extract_bundle(bundle_b64)
        all_items = list(_iter_jsonl(Path(PROMPTS_DIR) / "ifeval.jsonl"))
        for label, s1, prior in QUANT_SPECS:
            sdir = Path(tempfile.mkdtemp(prefix=f"ext16k_{label}_"))
            try:
                st1 = _stage_2shard(sdir, Path(s1), Path(SHARED_Q4_PLE))
                results[label] = _backfill_one_model(
                    model_label=label, staged_shard1=st1, prior_jsonl=Path(prior),
                    out_dir=out, all_items=all_items, parallel=16, slot_ctx=18432,
                    deadline_ts=deadline_ts,
                )
                _write_json_atomic(out / "backfill_summary.json", {"status": "running", "results": results, "wall_s": round(time.time() - t0, 2)})
                vol.commit()
            finally:
                shutil.rmtree(sdir, ignore_errors=True)
        all_ok = all(v["merged_ok_total"] >= v["target_total"] for v in results.values())
        status = {"status": "ok" if all_ok else "partial", "results": results, "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "backfill_summary.json", status)
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "results": results}
        raise
    finally:
        _finalize(out, t0, "H200-4c-64G-ext16k-quant6", 720, status)
    return status


@app.function(
    image=gpu_image, gpu="H200", cpu=4.0, memory=98304, volumes={"/results": vol}, secrets=_HF_SECRETS,
    timeout=660, startup_timeout=180, retries=0, max_containers=1,
    min_containers=0, buffer_containers=0, scaledown_window=2, single_use_containers=True,
)
def run_bf16_ext16k(job: str, bundle_b64: str) -> Dict[str, Any]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)
    deadline_ts = t0 + 580.0
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["LD_LIBRARY_PATH"] = "/app:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["OMP_NUM_THREADS"] = "4"
    dl_dir = Path("/tmp/bf16_ext_dl")
    stage_dir = Path("/tmp/bf16_ext_stage")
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
        print(f"[ext16k:bf16_ref] Downloaded shard-3 in {dl_s}s", flush=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        st1 = stage_dir / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        os.symlink(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf", str(st1))
        os.symlink(f"{CACHE_DIR}/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf", str(stage_dir / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf"))
        os.symlink(str(s3), str(stage_dir / "Qwen4-35B-A3B-BF16-00003-of-00003.gguf"))

        all_items = list(_iter_jsonl(Path(PROMPTS_DIR) / "ifeval.jsonl"))
        res = _backfill_one_model(
            model_label="bf16_ref", staged_shard1=st1, prior_jsonl=Path(BF16_PRIOR_JSONL),
            out_dir=out, all_items=all_items, parallel=16, slot_ctx=18432,
            deadline_ts=deadline_ts,
        )
        status = {"status": "ok" if res["merged_ok_total"] >= res["target_total"] else "partial", "download_s": dl_s, "result": res, "wall_s": round(time.time() - t0, 2)}
        _write_json_atomic(out / "backfill_summary.json", status)
    except Exception as exc:
        status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        _finalize(out, t0, "H200-4c-96G-ext16k-bf16", 480, status)
    return status


@app.local_entrypoint()
def main(stage: str = "quant6", job: str = "q4_rb_ext16k_test") -> None:
    b64 = base64.b64encode(_build_bundle(REPO_ROOT)).decode("ascii")
    if stage == "quant6":
        res = run_quant6_ext16k.remote(job=job, bundle_b64=b64)
    elif stage == "bf16":
        res = run_bf16_ext16k.remote(job=job, bundle_b64=b64)
    else:
        raise ValueError(f"Unknown --stage {stage!r}")
    print(json.dumps(res, indent=2), flush=True)
