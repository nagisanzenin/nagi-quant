"""Parallel Wall-Clock Sprint Modal Runner for Nagi-Apex (Pillar 8).

Reuses the exact cached `spin_image` (0s build!) and caps CPU threads (`OMP_NUM_THREADS=4`) so zero burst billing.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "nagi-apex-sprint"
VOLUME_NAME = "unilut3-results"

PROJECT_ITEMS = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/eval_harness.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/run_post_rco.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/run_apex.py",
    "src/nagi_quant/run_sprint.py",
    "src/nagi_quant/e20_core.py",
    "src/nagi_quant/e20_pipeline.py",
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Exact same image definition as modal_apex.py -> 0s rebuild!
spin_image = (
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


def _build_bundle(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        seen = set()
        for item in PROJECT_ITEMS:
            p = repo_root / item
            if not p.exists():
                raise FileNotFoundError(f"Missing required bundle item: {p}")
            tf.add(p, arcname=str(p.relative_to(repo_root)))
            seen.add(p.resolve())
        pkg_dir = repo_root / "src" / "nagi_quant"
        if pkg_dir.is_dir():
            for p in sorted(pkg_dir.glob("*.py")):
                if p.resolve() not in seen:
                    tf.add(p, arcname=str(p.relative_to(repo_root)))
                    seen.add(p.resolve())
    return buf.getvalue()


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def _exec_bounded(
    job: str,
    bundle_b64: str,
    cmd: str,
    work_s: int,
    hw_label: str,
    omp_threads: int = 4,
) -> Dict[str, object]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
    out.mkdir(parents=True)

    root = Path("/root/proj")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(root)

    omp_s = str(int(omp_threads))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": omp_s,
        "OPENBLAS_NUM_THREADS": omp_s,
        "MKL_NUM_THREADS": omp_s,
        "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": str(root / "src"),
        "OUT": str(out),
    }
    print("+", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=root, env=env, start_new_session=True)
    status: Dict[str, object] = {"status": "ok"}
    try:
        rc = p.wait(timeout=work_s)
        if rc != 0:
            status = {"status": "failed", "cmd": cmd, "rc": rc}
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        status = {"status": "deadline", "cmd": cmd}

    _write_json_atomic(
        out / "compute.json",
        {"wall_s": round(time.time() - t0, 2), "hardware": hw_label, "work_s": work_s},
    )
    _write_json_atomic(out / "status.json", status)
    vol.commit()
    return status


def _exec_bounded_steps(
    job: str,
    bundle_b64: str,
    step_cmds: List[Tuple[str, str]],
    work_s: int,
    hw_label: str,
    omp_threads: int = 4,
) -> Dict[str, object]:
    """Run sequential shell steps inside one bounded container, calling vol.commit() after EVERY step."""
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
    out.mkdir(parents=True)

    root = Path("/root/proj")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(root)

    omp_s = str(int(omp_threads))
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": omp_s,
        "OPENBLAS_NUM_THREADS": omp_s,
        "MKL_NUM_THREADS": omp_s,
        "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": str(root / "src"),
        "OUT": str(out),
    }
    status: Dict[str, object] = {"status": "ok", "steps": []}
    for step_name, cmd in step_cmds:
        rem = max(10.0, float(work_s) - (time.time() - t0))
        t_st = time.time()
        print(f"+ [{step_name}] {cmd}", flush=True)
        p = subprocess.Popen(cmd, shell=True, cwd=root, env=env, start_new_session=True)
        try:
            rc = p.wait(timeout=rem)
            dt_st = round(time.time() - t_st, 2)
            if rc != 0:
                status = {"status": "failed", "step": step_name, "cmd": cmd, "rc": rc, "wall_s": dt_st}
                vol.commit()
                break
            status["steps"].append({"step": step_name, "status": "ok", "wall_s": dt_st})
            vol.commit()
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            status = {"status": "deadline", "step": step_name, "cmd": cmd}
            vol.commit()
            break

    _write_json_atomic(
        out / "compute.json",
        {"wall_s": round(time.time() - t0, 2), "hardware": hw_label, "work_s": work_s},
    )
    _write_json_atomic(out / "status.json", status)
    vol.commit()
    return status


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=540,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_gate0(job: str, bundle_b64: str, unsloth_gguf: str, stage3_gguf: str, stage4_gguf: str, n_math: int = 64) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint gate0 --out $OUT --cache /results/cache "
        f"--unsloth-gguf '{unsloth_gguf}' --stage3-gguf '{stage3_gguf}' --stage4-gguf '{stage4_gguf}' --n-math {n_math}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 480, "H200-4c-32G-gate0")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=720,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_jinja_prep(job: str, bundle_b64: str, cal_seqs: int = 384) -> Dict[str, object]:
    cmd = f"python -m nagi_quant.run_sprint jinja-prep --out $OUT --cache /results/cache --cal-seqs {cal_seqs} --seq-len 1024"
    return _exec_bounded(job, bundle_b64, cmd, 660, "H200-4c-48G-jinja-prep")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=900,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_jinja_postrco(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    src_gguf: str,
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    steps: int = 80,
    polish_steps: int = 16,
    ctrl_weight: float = 2.5,
    rkl_weight: float = 0.0,
    freeze_output_norm: bool = False,
    lr_scale: float = 2.0e-4,
    lr_norm: float = 5.0e-5,
) -> Dict[str, object]:
    extra = f" --rkl-weight {rkl_weight}" if rkl_weight > 0 else ""
    if freeze_output_norm:
        extra += " --freeze-output-norm"
    cmd = (
        f"python -m nagi_quant.run_sprint jinja-postrco --out $OUT --prep-dir /results/{prep_dir} "
        f"--cache /results/cache --src-gguf '{src_gguf}' --dst-name '{dst_name}' "
        f"--steps {steps} --polish-steps {polish_steps} --grad-accum 4 "
        f"--lr-scale {lr_scale} --lr-norm {lr_norm} --lambda-margin 0.25 --margin-cap 2.0 "
        f"--ctrl-weight {ctrl_weight} --sweep-seqs 16{extra}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 820, "H200-4c-48G-jinja-postrco")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=540,
    startup_timeout=45,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_shard(job: str, bundle_b64: str, gguf: str, shard: str, reasoning_effort: str = "low", work_s: int = 480, parallel: int = 64) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-shard --out $OUT --cache /results/cache "
        f"--gguf '{gguf}' --shard {shard} --parallel {parallel} --reasoning-effort {reasoning_effort}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, f"H200-2c-24G-shard-{shard}")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=390,
    startup_timeout=45,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_xxs_gate(job: str, bundle_b64: str, gguf: str, prep_dir: str = "sprint_jinja_prep_v2", n_math: int = 128, parallel: int = 64) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-gate --out $OUT --cache /results/cache "
        f"--prep-dir /results/{prep_dir} --gguf '{gguf}' --n-math {n_math} --parallel {parallel}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 340, "H200-2c-32G-eval-xxs-gate")


@app.function(
    image=spin_image,
    gpu="A100-40GB",
    cpu=2.0,
    memory=16384,
    volumes={"/results": vol},
    timeout=900,
    startup_timeout=45,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_a100(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    unsloth_gguf: str = "",
    n_math: int = 128,
    tasks: str = "math,json",
    unsloth_tasks: str = "",
    parallel: int = 32,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
) -> Dict[str, object]:
    extra_u = f" --unsloth-gguf '{unsloth_gguf}'" if unsloth_gguf else ""
    extra_ut = f" --unsloth-tasks '{unsloth_tasks}'" if unsloth_tasks else ""
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}'{extra_u} --n-math {n_math} --tasks '{tasks}'{extra_ut} --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 820, "A100-40GB-2c-16G-eval")


@app.function(
    image=spin_image,
    gpu="A100-80GB",
    cpu=2.0,
    memory=16384,
    volumes={"/results": vol},
    timeout=1080,
    startup_timeout=45,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_a80(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    unsloth_gguf: str = "",
    n_math: int = 250,
    unsloth_math: int = 0,
    tasks: str = "mmlu,json",
    unsloth_tasks: str = "",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 1000,
) -> Dict[str, object]:
    extra_u = f" --unsloth-gguf '{unsloth_gguf}'" if unsloth_gguf else ""
    extra_ut = f" --unsloth-tasks '{unsloth_tasks}'" if unsloth_tasks else ""
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}'{extra_u} --n-math {n_math} --unsloth-math {unsloth_math} "
        f"--tasks '{tasks}'{extra_ut} --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "A100-80GB-2c-16G-eval")


@app.function(
    image=spin_image,
    gpu="A100-80GB",
    cpu=2.0,
    memory=16384,
    volumes={"/results": vol},
    timeout=950,
    startup_timeout=45,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_a80_950(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    n_math: int = 0,
    tasks: str = "mmlu,json",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 900,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}' --n-math {n_math} --tasks '{tasks}' --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "A100-80GB-2c-16G-eval-950")


@app.function(
    image=spin_image,
    gpu="A100-80GB",
    cpu=2.0,
    memory=16384,
    volumes={"/results": vol},
    timeout=600,
    startup_timeout=45,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_a80_fast(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    n_math: int = 0,
    tasks: str = "he",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 540,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}' --n-math {n_math} --tasks '{tasks}' --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "A100-80GB-2c-16G-eval-fast")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=600,
    startup_timeout=45,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_h200_600(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    unsloth_gguf: str = "",
    tasks: str = "math",
    unsloth_tasks: str = "",
    math_start: int = 0,
    math_end: int = 0,
    math_ranges: str = "",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 540,
) -> Dict[str, object]:
    extra_u = f" --unsloth-gguf '{unsloth_gguf}'" if unsloth_gguf else ""
    extra_ut = f" --unsloth-tasks '{unsloth_tasks}'" if unsloth_tasks else ""
    extra_r = f" --math-ranges '{math_ranges}'" if math_ranges else ""
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}'{extra_u} --n-math {math_end} --math-start {math_start} --math-end {math_end}{extra_r} "
        f"--tasks '{tasks}'{extra_ut} --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "H200-2c-24G-eval-600")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=660,
    startup_timeout=45,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_h200_660(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    tasks: str = "math",
    math_start: int = 0,
    math_end: int = 250,
    math_ranges: str = "",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 600,
) -> Dict[str, object]:
    extra_r = f" --math-ranges '{math_ranges}'" if math_ranges else ""
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}' --n-math {math_end} --math-start {math_start} --math-end {math_end}{extra_r} "
        f"--tasks '{tasks}' --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "H200-2c-24G-eval-660")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=720,
    startup_timeout=45,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_h200_720(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    tasks: str = "mmlu_ext300",
    math_start: int = 0,
    math_end: int = 0,
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    work_s: int = 660,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}' --n-math {math_end} --math-start {math_start} --math-end {math_end} "
        f"--tasks '{tasks}' --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, "H200-2c-24G-eval-720")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=480,
    startup_timeout=45,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_probe_xxs(job: str, bundle_b64: str, prep_dir: str = "sprint_jinja_prep_v2", n_math: int = 128) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint probe-xxs --out $OUT --cache /results/cache "
        f"--prep-dir /results/{prep_dir} --n-math {n_math}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 420, "H200-4c-32G-probe-xxs")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=1350,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_harmony_stage3(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str,
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf",
    n_cal: int = 160,
    fw_frac: float = 0.50,
    alpha_qep: float = 0.25,
    eval_math: int = 128,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex qep-ldlq --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --dst-name '{dst_name}' --n-cal {n_cal} --fw-frac {fw_frac} "
        f"--alpha-qep {alpha_qep} --kv-to-q8 --allow-mid-iq3s-donors --template-bf16 --skip-smoke "
        f"--eval-math {eval_math} --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, 1260, "H200-8c-64G-harmony-stage3")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=540,
    startup_timeout=45,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_prep_cdq_1m(job: str, bundle_b64: str, cal_seqs: int = 768) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint prep-cdq-1m --out $OUT --cache /results/cache "
        f"--reuse-val-dir /results/sprint_jinja_prep_v2 --cal-seqs {cal_seqs} --seq-len 1024"
    )
    return _exec_bounded(job, bundle_b64, cmd, 480, "H200-4c-48G-prep-cdq-1m")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=2400,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_compile_cdq_xxs(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str,
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf",
    n_cal: int = 512,
    cdq_passes: int = 1,
    cdq_alpha: float = 0.30,
    alpha_qep: float = 0.20,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex qep-ldlq --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --dst-name '{dst_name}' --n-cal {n_cal} --fw-frac -1.0 "
        f"--alpha-qep {alpha_qep} --knee-kv-only --cdq-passes {cdq_passes} --cdq-alpha {cdq_alpha} "
        f"--full-tuple-ldlq --dual-oracle-guard --verify-logits --template-bf16 --skip-smoke --eval-math 0 --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, 2280, "H200-8c-64G-compile-cdq-xxs")


@app.function(
    image=spin_image,
    gpu="L40S",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=240,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_probe_e18a(
    job: str,
    bundle_b64: str,
    prep_dir: str = "prep_cdq_1m_v2",
    nagi_gguf: str = "/results/compile_cdq_xxs_v5/Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf",
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint probe-e18a --out \"$OUT\" "
        f"--prep-dir /results/{prep_dir} --nagi-gguf {nagi_gguf} --skip-bf16"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=180, hw_label="L40S-2c-24G-probe-e18a")


@app.function(
    image=spin_image,
    gpu="H100",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=2900,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_compile_cdq_v2_h100(
    job: str,
    bundle_b64: str,
    prep_dir: str = "prep_cdq_1m_v2",
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-v2.gguf",
    n_cal: int = 512,
    cdq_passes: int = 1,
    cdq_alpha: float = 0.25,
    alpha_qep: float = 0.15,
    lambda_v: float = 0.15,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex qep-ldlq --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --dst-name '{dst_name}' --n-cal {n_cal} --fw-frac 0.55 "
        f"--alpha-qep {alpha_qep} --knee-kv-only --cdq-passes {cdq_passes} --cdq-alpha {cdq_alpha} "
        f"--v2-balanced --lambda-v {lambda_v} --pareto-fw-tol 1.000 "
        f"--full-tuple-ldlq --dual-oracle-guard --verify-logits --template-bf16 --skip-smoke --eval-math 0 --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=2700, hw_label="H100-4c-48G-compile-cdq-v2")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=1920,
    startup_timeout=45,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_v2_single_h200(
    job: str,
    bundle_b64: str,
    nagi_gguf: str,
    tasks: str = "he,mmlu,json,math",
    parallel: int = 64,
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-xxs-paired --out $OUT --cache /results/cache "
        f"--nagi-gguf '{nagi_gguf}' --n-math 500 --math-start 0 --math-end 500 "
        f"--tasks '{tasks}' --parallel {parallel} "
        f"--math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=1800, hw_label="H200-2c-24G-eval-v2-full")


@app.function(
    image=spin_image,
    gpu="H100",
    cpu=2.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=3660,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_compile_e18c_h100(
    job: str,
    bundle_b64: str,
    prep_dir: str = "prep_cdq_1m_v2",
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e18c.gguf",
    n_cal: int = 512,
    cdq_passes: int = 1,
    cdq_alpha: float = 0.20,
    alpha_qep: float = 0.15,
    lambda_v: float = 0.15,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex qep-ldlq --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --dst-name '{dst_name}' --n-cal {n_cal} --fw-frac 0.55 "
        f"--alpha-qep {alpha_qep} --e18c-plan --cdq-passes {cdq_passes} --cdq-alpha {cdq_alpha} "
        f"--v2-balanced --lambda-v {lambda_v} --pareto-fw-tol 1.000 --probe-fd-awq "
        f"--disjoint-guard-val --skip-baseline-val64 --full-tuple-ldlq --dual-oracle-guard "
        f"--verify-logits --template-bf16 --skip-smoke --eval-math 0 --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=3300, hw_label="H100-2c-32G-compile-e18c", omp_threads=2)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=24576,
    volumes={"/results": vol},
    timeout=4500,
    startup_timeout=45,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_pooled_eval_v2_h200(
    job: str,
    bundle_b64: str,
    gguf: str,
    parallel: int = 96,
    threads_http: int = 16,
    ctx_size: int = 10240,
    math_max_tokens: int = 8192,
    mmlu_max_tokens: int = 8192,
    he_max_tokens: int = 8192,
    json_max_tokens: int = 8192,
    tasks: str = "math,mmlu,he,json",
    math_start: int = 0,
    math_end: int = 0,
    n_samples: int = 1,
    seed_start: int = 0,
    skip_json: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 1,
    reasoning_effort: str = "low",
    work_s: int = 4200,
) -> Dict[str, object]:
    extra_json = " --skip-json" if skip_json else ""
    cmd = (
        f"python -m nagi_quant.run_sprint pooled-eval-v2 --out $OUT --cache /results/cache "
        f"--gguf '{_results_path(gguf)}' --parallel {parallel} --threads-http {threads_http} "
        f"--ctx-size {ctx_size} --math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens} "
        f"--he-max-tokens {he_max_tokens} --json-max-tokens {json_max_tokens} "
        f"--tasks '{tasks}' --math-start {math_start} --math-end {math_end} "
        f"--n-samples {n_samples} --seed-start {seed_start}{extra_json} "
        f"--temperature {temperature} --top-p {top_p} --top-k {top_k} "
        f"--reasoning-effort '{reasoning_effort}'"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=min(int(work_s), 4320), hw_label="H200-2c-24G-pooled-eval-v2", omp_threads=2)


def _results_path(path_or_rel: str) -> str:
    p = path_or_rel.strip()
    if p.startswith("/"):
        return p
    return f"/results/{p}"


@app.function(
    image=spin_image,
    cpu=4.0,
    memory=16384,
    volumes={"/results": vol},
    timeout=1200,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_prep_v3_cpu(
    job: str,
    bundle_b64: str,
    fw_docs: int = 1600,
    fw_skip: int = 3000,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint prep-v3-cpu --out $OUT --cache /results/cache "
        f"--fw-docs {fw_docs} --fw-skip {fw_skip}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=1050, hw_label="CPU-4c-16G-prep-v3-cpu", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=2700,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_prep_v3_gpu_h200(
    job: str,
    bundle_b64: str,
    cpu_dir: str,
    cal_seqs: int = 1536,
    seq_len: int = 1024,
    val64_dir: str = "sprint_jinja_prep_v2",
    parallel: int = 64,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint prep-v3-gpu --out $OUT --cpu-dir '{_results_path(cpu_dir)}' "
        f"--cache /results/cache --val64-dir '{_results_path(val64_dir)}' "
        f"--cal-seqs {cal_seqs} --seq-len {seq_len} --parallel {parallel}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=2550, hw_label="H200-4c-48G-prep-v3-gpu", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H100",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=1500,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e19_stage2_h100(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf",
    n_cal: int = 1024,
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    fw_frac: float = 0.55,
    work_s: int = 1320,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex e19-surgical-s1a --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}' --stage2-gguf '{stage2_gguf}' "
        f"--dst-name '{dst_name}' --n-cal {n_cal} --shrinkage-eta {shrinkage_eta} "
        f"--cdq-passes {cdq_passes} --fw-frac {fw_frac} --skip-verify --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=min(work_s, 1380), hw_label="H100-4c-48G-e19-stage2", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=3000,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e19_stage3_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    s1a_gguf: str,
    unsloth_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf",
    val64_dir: str = "sprint_jinja_prep_v2",
    steps: int = 92,
    grad_accum: int = 8,
    micro_bs: int = 2,
    lr_scale: float = 1.5e-4,
    lr_norm: float = 4.0e-5,
    alpha_skew: float = 0.10,
    rkl_weight: float = 0.35,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: float = 0.50,
    lambda_margin: float = 0.20,
    lambda_beta: float = 0.50,
    ctrl_weight: float = 2.5,
    eval_every: int = 23,
    sweep_seqs: int = 32,
    skip_smoke: bool = False,
    work_s: int = 2800,
) -> Dict[str, object]:
    extra = " --skip-smoke" if skip_smoke else ""
    cmd = (
        f"python -m nagi_quant.run_sprint e19-tail-opkl --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}' --src-gguf '{_results_path(s1a_gguf)}' "
        f"--dst-name '{dst_name}' --cache /results/cache "
        f"--val64-dir '{_results_path(val64_dir)}' --unsloth-gguf '{unsloth_gguf}' "
        f"--steps {steps} --grad-accum {grad_accum} --micro-bs {micro_bs} "
        f"--lr-scale {lr_scale} --lr-norm {lr_norm} --grad-clip 1.0 "
        f"--alpha-skew {alpha_skew} --rkl-weight {rkl_weight} --tau0 {tau0} "
        f"--huber-delta {huber_delta} --beta-tail {beta_tail} "
        f"--lambda-margin {lambda_margin} --margin-cap 2.0 --lambda-beta {lambda_beta} "
        f"--ctrl-weight {ctrl_weight} --eval-every {eval_every} --sweep-seqs {sweep_seqs}{extra}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=min(work_s, 2880), hw_label="H200-4c-48G-e19-stage3", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=3000,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e19_stage23_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    s1a_name: str = "Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf",
    val64_dir: str = "sprint_jinja_prep_v2",
    n_cal: int = 1024,
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    fw_frac: float = 0.55,
    steps: int = 92,
    grad_accum: int = 8,
    micro_bs: int = 2,
    lr_scale: float = 1.5e-4,
    lr_norm: float = 4.0e-5,
    alpha_skew: float = 0.10,
    rkl_weight: float = 0.35,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: float = 0.50,
    lambda_margin: float = 0.20,
    lambda_beta: float = 0.50,
    ctrl_weight: float = 2.5,
    eval_every: int = 23,
    sweep_seqs: int = 32,
    skip_smoke: bool = False,
    work_s: int = 2800,
) -> Dict[str, object]:
    """Chained Stage 2 (Plan S1a + vol.commit()) -> Stage 3 (Tail-OPKL + 8 Kill Gates) in one H200-4c-48G container."""
    cmd_s2 = (
        f"python -m nagi_quant.run_apex e19-surgical-s1a --out $OUT/stage2_s1a "
        f"--prep-dir '{_results_path(prep_dir)}' --stage2-gguf '{stage2_gguf}' "
        f"--dst-name '{s1a_name}' --n-cal {n_cal} --shrinkage-eta {shrinkage_eta} "
        f"--cdq-passes {cdq_passes} --fw-frac {fw_frac} --skip-verify --cache /results/cache"
    )
    extra = " --skip-smoke" if skip_smoke else ""
    cmd_s3 = (
        f"python -m nagi_quant.run_sprint e19-tail-opkl --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}' --src-gguf $OUT/stage2_s1a/'{s1a_name}' "
        f"--dst-name '{dst_name}' --cache /results/cache "
        f"--val64-dir '{_results_path(val64_dir)}' --unsloth-gguf '{stage2_gguf}' "
        f"--steps {steps} --grad-accum {grad_accum} --micro-bs {micro_bs} "
        f"--lr-scale {lr_scale} --lr-norm {lr_norm} --grad-clip 1.0 "
        f"--alpha-skew {alpha_skew} --rkl-weight {rkl_weight} --tau0 {tau0} "
        f"--huber-delta {huber_delta} --beta-tail {beta_tail} "
        f"--lambda-margin {lambda_margin} --margin-cap 2.0 --lambda-beta {lambda_beta} "
        f"--ctrl-weight {ctrl_weight} --eval-every {eval_every} --sweep-seqs {sweep_seqs}{extra}"
    )
    return _exec_bounded_steps(
        job,
        bundle_b64,
        [("stage2_s1a", cmd_s2), ("stage3_tail_opkl", cmd_s3)],
        work_s=min(work_s, 2880),
        hw_label="H200-4c-48G-e19-stage23",
        omp_threads=4,
    )


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=2.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=840,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e20_canary_h200(
    job: str,
    bundle_b64: str,
    s1a_gguf: str = "/results/e19_stage23_v1/stage2_s1a/Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf",
    e19_gguf: str = "/results/e19_stage23_v1/Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf",
    norm_scale: float = 1.015,
    max_tokens: int = 2560,
    ctx_size: int = 3584,
    parallel: int = 32,
    top_k: int = 40,
    skip_step0b: bool = False,
    work_s: int = 720,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 720)
    extra = " --skip-step0b" if skip_step0b else ""
    cmd = (
        f"python -m nagi_quant.run_sprint e20-canary --out $OUT --cache /results/cache "
        f"--s1a-gguf '{_results_path(s1a_gguf)}' --e19-gguf '{_results_path(e19_gguf)}' "
        f"--norm-scale {norm_scale} --max-tokens {max_tokens} --ctx-size {ctx_size} "
        f"--parallel {parallel} --top-k {top_k} --work-s {eff_ws}{extra}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-2c-32G-e20-canary", omp_threads=2)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=1020,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e20_onpolicy_prep_h200(
    job: str,
    bundle_b64: str,
    student_gguf: str,
    prep_dir: str = "e19_prep_v3_gpu",
    cpu_dir: str = "e19_prep_v3_cpu_v2",
    target_seqs: int = 384,
    raw_prompts: int = 520,
    seq_len: int = 1024,
    n_predict: int = 1024,
    parallel: int = 96,
    top_k: int = 40,
    work_s: int = 900,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 900)
    extra_cpu = f" --cpu-dir '{_results_path(cpu_dir)}'" if cpu_dir.strip() else ""
    cmd = (
        f"python -m nagi_quant.run_sprint e20-onpolicy-prep --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}'{extra_cpu} "
        f"--student-gguf '{_results_path(student_gguf)}' --cache /results/cache "
        f"--target-seqs {target_seqs} --raw-prompts {raw_prompts} --seq-len {seq_len} "
        f"--n-predict {n_predict} --parallel {parallel} --top-k {top_k} --work-s {eff_ws}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-4c-48G-e20-onpolicy-prep", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=1320,
    startup_timeout=60,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e20_stage2_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str = "e19_prep_v3_gpu",
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "",
    plan: str = "s2_zeronope",
    n_cal: int = 1024,
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    fw_frac: float = 0.55,
    enable_vo_gauge: bool = False,
    vo_gauge_layers: str = "0,1,2,3",
    work_s: int = 1050,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 1140)
    extra_dst = f" --dst-name '{dst_name}'" if dst_name.strip() else ""
    extra_vo = (
        f" --enable-vo-gauge --vo-gauge-layers '{vo_gauge_layers}'"
        if enable_vo_gauge
        else ""
    )
    cmd = (
        f"python -m nagi_quant.run_apex e20-surgical-s2 --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}' --stage2-gguf '{_results_path(stage2_gguf)}' "
        f"--plan '{plan}'{extra_dst} --n-cal {n_cal} --shrinkage-eta {shrinkage_eta} "
        f"--cdq-passes {cdq_passes} --fw-frac {fw_frac}{extra_vo} --skip-verify --cache /results/cache"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-4c-48G-e20-stage2", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=4200,
    startup_timeout=60,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e20_stage3_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    s1a_gguf: str,
    onpolicy_dir: str = "",
    unsloth_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf",
    val64_dir: str = "sprint_jinja_prep_v2",
    steps: int = 120,
    grad_accum: int = 8,
    micro_bs: int = 2,
    lr_scale: float = 1.5e-4,
    lr_norm: float = 1.5e-5,
    wd_prox: float = 50.0,
    max_rel_drift: float = 0.02,
    fkl_off_weight: float = 0.30,
    jsd4_off_weight: float = 0.70,
    fkl_on_weight: float = 0.25,
    srkl_on_weight: float = 0.75,
    alpha_skew: float = 0.10,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: float = 0.35,
    tail_target: str = "jsd4",
    beta_tail_fkl: float = 0.0,
    tau0_fkl: float = 0.35,
    beta_tail_jsd4: float = 0.0,
    tau0_jsd4: float = 0.25,
    lambda_margin: float = 0.20,
    margin_cap: float = 6.0,
    lambda_beta_tgt: float = 6.0,
    lambda_beta_floor: float = 16.0,
    delta_beta: float = 0.025,
    beta_target_offset: float = -1.0,
    beta_target_cap: float = 0.986,
    beta_upper: float = 1.015,
    onpolicy_domains: str = "",
    longcot_dir: str = "",
    val_long_dir: str = "",
    ctrl_weight: float = 2.5,
    eval_every: int = 30,
    sweep_seqs: int = 32,
    polyak_every: int = 0,
    polyak_sweep_seqs: Optional[int] = None,
    polyak_mults: str = "1.0,0.33,0.10",
    skip_polyak: bool = False,
    skip_smoke: bool = False,
    work_s: int = 3900,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 4020)
    eff_polyak_sw = int(sweep_seqs if polyak_sweep_seqs is None else polyak_sweep_seqs)
    extra_op = f" --onpolicy-dir '{_results_path(onpolicy_dir)}'" if onpolicy_dir.strip() else ""
    extra_doms = f" --onpolicy-domains '{onpolicy_domains}'" if onpolicy_domains.strip() else ""
    extra_lc = f" --longcot-dir '{_results_path(longcot_dir)}'" if longcot_dir.strip() else ""
    extra_vl = f" --val-long-dir '{_results_path(val_long_dir)}'" if val_long_dir.strip() else ""
    extra_flags = (" --skip-polyak" if skip_polyak else "") + (" --skip-smoke" if skip_smoke else "")
    cmd = (
        f"python -m nagi_quant.run_sprint e20-tail-opkl --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}'{extra_op}{extra_doms}{extra_lc}{extra_vl} "
        f"--src-gguf '{_results_path(s1a_gguf)}' "
        f"--dst-name '{dst_name}' --cache /results/cache "
        f"--val64-dir '{_results_path(val64_dir)}' --unsloth-gguf '{_results_path(unsloth_gguf)}' "
        f"--steps {steps} --grad-accum {grad_accum} --micro-bs {micro_bs} "
        f"--lr-scale {lr_scale} --lr-norm {lr_norm} --wd-prox {wd_prox} --max-rel-drift {max_rel_drift} "
        f"--grad-clip 1.0 --fkl-off-weight {fkl_off_weight} --jsd4-off-weight {jsd4_off_weight} "
        f"--fkl-on-weight {fkl_on_weight} --srkl-on-weight {srkl_on_weight} "
        f"--alpha-skew {alpha_skew} --tau0 {tau0} --huber-delta {huber_delta} --beta-tail {beta_tail} "
        f"--tail-target '{tail_target}' --beta-tail-fkl {beta_tail_fkl} --tau0-fkl {tau0_fkl} "
        f"--beta-tail-jsd4 {beta_tail_jsd4} --tau0-jsd4 {tau0_jsd4} "
        f"--lambda-margin {lambda_margin} --margin-cap {margin_cap} "
        f"--lambda-beta-tgt {lambda_beta_tgt} --lambda-beta-floor {lambda_beta_floor} --delta-beta {delta_beta} "
        f"--beta-target-offset {beta_target_offset} --beta-target-cap {beta_target_cap} --beta-upper {beta_upper} "
        f"--ctrl-weight {ctrl_weight} --eval-every {eval_every} "
        f"--polyak-every {polyak_every} --polyak-sweep-seqs {eff_polyak_sw} --polyak-mults '{polyak_mults}' "
        f"--work-s {eff_ws}{extra_flags}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-4c-48G-e20-stage3", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=1800,
    startup_timeout=60,
    retries=0,
    max_containers=2,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e21_longcot_prep_h200(
    job: str,
    bundle_b64: str,
    gguf: str,
    bf16_dir: str = "/results/cache/glimmer_ggufs",
    prep_dir: str = "e19_prep_v3_gpu",
    n_train: int = 192,
    n_val: int = 64,
    seq_len: int = 2048,
    min_gen_tok: int = 700,
    temperature: float = 0.2,
    parallel: int = 64,
    reasoning_effort: str = "low",
    ood_suite: str = "",
    unsloth_gguf: str = "",
    work_s: int = 1620,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 1650)
    extra_bf16 = f" --bf16-dir '{_results_path(bf16_dir)}'" if bf16_dir.strip() else ""
    extra_u = f" --unsloth-gguf '{_results_path(unsloth_gguf)}'" if unsloth_gguf.strip() else ""
    extra_ood = f" --ood-suite '{_results_path(ood_suite)}'" if ood_suite.strip() else ""
    cmd = (
        f"python -m nagi_quant.run_sprint e21-longcot-prep "
        f"--gguf '{_results_path(gguf)}'{extra_bf16} "
        f"--prep-dir '{_results_path(prep_dir)}' --out-dir $OUT "
        f"--n-train {n_train} --n-val {n_val} --seq-len {seq_len} "
        f"--min-gen-tok {min_gen_tok} --temperature {temperature} "
        f"--parallel {parallel} --reasoning-effort '{reasoning_effort}' "
        f"--work-s {eff_ws}{extra_u}{extra_ood}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-4c-48G-e21-longcot-prep", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=1320,
    startup_timeout=60,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e21_ood_gate_h200(
    job: str,
    bundle_b64: str,
    gguf: str,
    prep_dir: str = "e19_prep_v3_gpu",
    val_long_dir: str = "",
    unsloth_ood_summary: str = "",
    s3_summary: str = "",
    suite_cache: str = "/results/e21_ood_suite_v1/suite.json",
    longcot_prompts: str = "",
    bf16_dir: str = "",
    skip_val_eval: bool = False,
    beta_upper: float = 0.994,
    parallel: int = 48,
    max_tokens: int = 4096,
    work_s: int = 1050,
) -> Dict[str, object]:
    eff_ws = min(int(work_s), 1140)
    extra = ""
    if val_long_dir.strip():
        extra += f" --val-long-dir '{_results_path(val_long_dir)}'"
    if unsloth_ood_summary.strip():
        extra += f" --unsloth-ood-summary '{_results_path(unsloth_ood_summary)}'"
    if s3_summary.strip():
        extra += f" --s3-summary '{_results_path(s3_summary)}'"
    if suite_cache.strip():
        extra += f" --suite-cache '{_results_path(suite_cache)}'"
    if longcot_prompts.strip():
        extra += f" --longcot-prompts '{_results_path(longcot_prompts)}'"
    if bf16_dir.strip():
        extra += f" --bf16-dir '{_results_path(bf16_dir)}'"
    if skip_val_eval:
        extra += " --skip-val-eval"
    cmd = (
        f"python -m nagi_quant.run_sprint e21-ood-gate "
        f"--gguf '{_results_path(gguf)}' --prep-dir '{_results_path(prep_dir)}' "
        f"--out-dir $OUT --beta-upper {beta_upper} --parallel {parallel} "
        f"--max-tokens {max_tokens} --work-s {eff_ws}{extra}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=eff_ws, hw_label="H200-4c-48G-e21-ood-gate", omp_threads=4)


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=3600,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_e20_stage23_h200(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    onpolicy_dir: str = "",
    stage2_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
    s2_name: str = "Muse-Glimmer-1.5-30B-Nagi-E20-S2.gguf",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf",
    plan: str = "s2_zeronope",
    val64_dir: str = "sprint_jinja_prep_v2",
    n_cal: int = 1024,
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    fw_frac: float = 0.55,
    steps: int = 120,
    grad_accum: int = 8,
    micro_bs: int = 2,
    lr_scale: float = 1.5e-4,
    lr_norm: float = 1.5e-5,
    wd_prox: float = 50.0,
    max_rel_drift: float = 0.02,
    fkl_off_weight: float = 0.30,
    jsd4_off_weight: float = 0.70,
    fkl_on_weight: float = 0.25,
    srkl_on_weight: float = 0.75,
    alpha_skew: float = 0.10,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: float = 0.35,
    lambda_margin: float = 0.20,
    margin_cap: float = 6.0,
    lambda_beta_tgt: float = 6.0,
    lambda_beta_floor: float = 16.0,
    delta_beta: float = 0.025,
    ctrl_weight: float = 2.5,
    eval_every: int = 30,
    sweep_seqs: int = 32,
    skip_polyak: bool = False,
    skip_smoke: bool = False,
    work_s: int = 3420,
) -> Dict[str, object]:
    """Chained E20 Stage 2 + vol.commit() -> Stage 3 (E20 Tail-OPKL + 132-gen Hard Smoke) in one H200 container."""
    eff_ws = min(int(work_s), 3420)
    cmd_s2 = (
        f"python -m nagi_quant.run_apex e20-surgical-s2 --out $OUT/stage2_e20 "
        f"--prep-dir '{_results_path(prep_dir)}' --stage2-gguf '{_results_path(stage2_gguf)}' "
        f"--plan '{plan}' --dst-name '{s2_name}' --n-cal {n_cal} --shrinkage-eta {shrinkage_eta} "
        f"--cdq-passes {cdq_passes} --fw-frac {fw_frac} --skip-verify --cache /results/cache"
    )
    extra_op = f" --onpolicy-dir '{_results_path(onpolicy_dir)}'" if onpolicy_dir.strip() else ""
    extra_flags = (" --skip-polyak" if skip_polyak else "") + (" --skip-smoke" if skip_smoke else "")
    cmd_s3 = (
        f"python -m nagi_quant.run_sprint e20-tail-opkl --out $OUT "
        f"--prep-dir '{_results_path(prep_dir)}'{extra_op} --src-gguf $OUT/stage2_e20/'{s2_name}' "
        f"--dst-name '{dst_name}' --cache /results/cache "
        f"--val64-dir '{_results_path(val64_dir)}' --unsloth-gguf '{_results_path(stage2_gguf)}' "
        f"--steps {steps} --grad-accum {grad_accum} --micro-bs {micro_bs} "
        f"--lr-scale {lr_scale} --lr-norm {lr_norm} --wd-prox {wd_prox} --max-rel-drift {max_rel_drift} "
        f"--grad-clip 1.0 --fkl-off-weight {fkl_off_weight} --jsd4-off-weight {jsd4_off_weight} "
        f"--fkl-on-weight {fkl_on_weight} --srkl-on-weight {srkl_on_weight} "
        f"--alpha-skew {alpha_skew} --tau0 {tau0} --huber-delta {huber_delta} --beta-tail {beta_tail} "
        f"--lambda-margin {lambda_margin} --margin-cap {margin_cap} "
        f"--lambda-beta-tgt {lambda_beta_tgt} --lambda-beta-floor {lambda_beta_floor} --delta-beta {delta_beta} "
        f"--ctrl-weight {ctrl_weight} --eval-every {eval_every} --sweep-seqs {sweep_seqs} "
        f"--work-s {min(2880, max(600, eff_ws - 540))}{extra_flags}"
    )
    return _exec_bounded_steps(
        job,
        bundle_b64,
        [("stage2_e20", cmd_s2), ("stage3_e20_tail_opkl", cmd_s3)],
        work_s=eff_ws,
        hw_label="H200-4c-48G-e20-stage23",
        omp_threads=4,
    )


@app.local_entrypoint()
def main(
    action: str = "",
    job: str = "",
    mode: str = "",
    unsloth_gguf: Optional[str] = None,
    stage3_gguf: str = "/results/nagi_apex_pareto_v1/stage3/Muse-Glimmer-1.5-30B-Nagi-Apex-Stage3.gguf",
    stage4_gguf: str = "/results/nagi_apex_postrco_v1/Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    n_math: int = 64,
    cal_seqs: Optional[int] = None,
    prep_dir: str = "",
    src_gguf: str = "",
    dst_name: Optional[str] = None,
    steps: Optional[int] = None,
    polish_steps: int = 16,
    ctrl_weight: float = 2.5,
    rkl_weight: Optional[float] = None,
    freeze_output_norm: bool = False,
    lr_scale: Optional[float] = None,
    lr_norm: Optional[float] = None,
    gguf: str = "",
    shard: str = "math_a",
    tasks: str = "math,json",
    unsloth_tasks: str = "",
    math_max_tokens: Optional[int] = None,
    mmlu_max_tokens: Optional[int] = None,
    parallel: Optional[int] = None,
    unsloth_math: int = 0,
    work_s: Optional[int] = None,
    math_start: int = 0,
    math_end: int = 0,
    math_ranges: str = "",
    n_samples: int = 1,
    seed_start: int = 0,
    skip_json: bool = False,
    temperature: Optional[float] = None,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    ctx_size: Optional[int] = None,
    he_max_tokens: int = 8192,
    json_max_tokens: int = 8192,
    max_tokens: Optional[int] = None,
    cpu_dir: str = "",
    fw_docs: int = 1600,
    fw_skip: int = 3000,
    seq_len: Optional[int] = None,
    val64_dir: str = "sprint_jinja_prep_v2",
    s1a_gguf: str = "",
    shrinkage_eta: float = 0.28,
    cdq_passes: int = 2,
    fw_frac: float = 0.55,
    enable_vo_gauge: bool = False,
    vo_gauge_layers: str = "0,1,2,3",
    grad_accum: int = 8,
    micro_bs: int = 2,
    alpha_skew: float = 0.10,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: Optional[float] = None,
    tail_target: str = "jsd4",
    beta_tail_fkl: float = 0.0,
    tau0_fkl: float = 0.35,
    beta_tail_jsd4: float = 0.0,
    tau0_jsd4: float = 0.25,
    lambda_margin: float = 0.20,
    lambda_beta: float = 0.50,
    eval_every: Optional[int] = None,
    sweep_seqs: int = 32,
    polyak_every: int = 0,
    polyak_sweep_seqs: Optional[int] = None,
    polyak_mults: str = "1.0,0.33,0.10",
    skip_polyak: bool = False,
    skip_smoke: bool = False,
    e19_gguf: str = "/results/e19_stage23_v1/Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf",
    norm_scale: float = 1.015,
    skip_step0b: bool = False,
    student_gguf: str = "",
    onpolicy_dir: str = "",
    onpolicy_domains: str = "",
    longcot_dir: str = "",
    val_long_dir: str = "",
    target_seqs: int = 384,
    raw_prompts: int = 520,
    n_predict: int = 1024,
    plan: str = "s2_zeronope",
    wd_prox: float = 50.0,
    max_rel_drift: float = 0.02,
    fkl_off_weight: float = 0.30,
    jsd4_off_weight: float = 0.70,
    fkl_on_weight: float = 0.25,
    srkl_on_weight: float = 0.75,
    margin_cap: float = 6.0,
    lambda_beta_tgt: float = 6.0,
    lambda_beta_floor: float = 16.0,
    delta_beta: float = 0.025,
    beta_target_offset: float = -1.0,
    beta_target_cap: float = 0.986,
    beta_upper: Optional[float] = None,
    bf16_dir: str = "",
    n_train: int = 192,
    n_val: int = 64,
    min_gen_tok: int = 700,
    unsloth_ood_summary: str = "",
    s3_summary: str = "",
    suite_cache: str = "/results/e21_ood_suite_v1/suite.json",
    longcot_prompts: str = "",
    reasoning_effort: str = "low",
    ood_suite: str = "",
    skip_val_eval: bool = False,
) -> None:
    eff_action = (action or mode).strip()
    if not eff_action:
        raise ValueError("Must specify --action (or --mode)")
    if not job.strip():
        raise ValueError("Must specify --job")
    action = eff_action
    repo_root = Path(__file__).resolve().parents[1]
    b64 = base64.b64encode(_build_bundle(repo_root)).decode("ascii")
    default_unsloth_xs = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf"
    default_unsloth_xxs = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
    eff_unsloth_xs = default_unsloth_xs if unsloth_gguf is None else unsloth_gguf
    eff_work_default = 1000 if work_s is None else work_s

    if action == "gate0":
        res = sprint_gate0.remote(
            job=job, bundle_b64=b64, unsloth_gguf=eff_unsloth_xs,
            stage3_gguf=stage3_gguf, stage4_gguf=stage4_gguf, n_math=n_math,
        )
    elif action == "jinja_prep":
        res = sprint_jinja_prep.remote(job=job, bundle_b64=b64, cal_seqs=(384 if cal_seqs is None else cal_seqs))
    elif action == "jinja_postrco":
        res = sprint_jinja_postrco.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, src_gguf=src_gguf,
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf"),
            steps=(80 if steps is None else steps),
            polish_steps=polish_steps, ctrl_weight=ctrl_weight,
            rkl_weight=(0.0 if rkl_weight is None else rkl_weight),
            freeze_output_norm=freeze_output_norm,
            lr_scale=(2.0e-4 if lr_scale is None else lr_scale),
            lr_norm=(5.0e-5 if lr_norm is None else lr_norm),
        )
    elif action == "eval_shard":
        ws = 480 if shard in ("math500", "math_tail") else (420 if shard == "he_mmlu_json" else 360)
        res = sprint_eval_shard.remote(job=job, bundle_b64=b64, gguf=gguf, shard=shard, work_s=ws)
    elif action == "eval_xxs_gate":
        res = sprint_eval_xxs_gate.remote(
            job=job, bundle_b64=b64, gguf=gguf, prep_dir=(prep_dir or "sprint_jinja_prep_v2"), n_math=n_math,
        )
    elif action == "eval_a100":
        u_path = "" if eff_unsloth_xs == "none" else eff_unsloth_xs
        res = sprint_eval_a100.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path,
            n_math=n_math, tasks=tasks, unsloth_tasks=unsloth_tasks,
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
        )
    elif action == "eval_a80":
        u_path = "" if eff_unsloth_xs == "none" else eff_unsloth_xs
        res = sprint_eval_a80.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path,
            n_math=n_math, unsloth_math=unsloth_math, tasks=tasks, unsloth_tasks=unsloth_tasks,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=eff_work_default,
        )
    elif action == "eval_a80_fast":
        res = sprint_eval_a80_fast.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, n_math=n_math, tasks=tasks,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=min(eff_work_default, 540),
        )
    elif action == "eval_a80_950":
        res = sprint_eval_a80_950.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, n_math=n_math, tasks=tasks,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=min(eff_work_default, 900),
        )
    elif action == "eval_h200_600":
        u_path = "" if eff_unsloth_xs == "none" else eff_unsloth_xs
        res = sprint_eval_h200_600.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path, tasks=tasks, unsloth_tasks=unsloth_tasks,
            math_start=math_start, math_end=math_end, math_ranges=math_ranges,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=min(eff_work_default, 540),
        )
    elif action == "eval_h200_660":
        res = sprint_eval_h200_660.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, tasks=tasks,
            math_start=math_start, math_end=(math_end or n_math), math_ranges=math_ranges,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=min(eff_work_default, 600),
        )
    elif action == "eval_h200_720":
        res = sprint_eval_h200_720.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, tasks=tasks,
            math_start=math_start, math_end=math_end,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
            work_s=min(eff_work_default, 660),
        )
    elif action == "probe_xxs":
        res = sprint_probe_xxs.remote(job=job, bundle_b64=b64, prep_dir=(prep_dir or "sprint_jinja_prep_v2"), n_math=n_math)
    elif action == "harmony_stage3":
        res = sprint_harmony_stage3.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "sprint_jinja_prep_v2"),
            stage2_gguf=src_gguf, dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf"), eval_math=n_math,
        )
    elif action == "prep_cdq_1m":
        res = sprint_prep_cdq_1m.remote(job=job, bundle_b64=b64, cal_seqs=(768 if cal_seqs is None else cal_seqs))
    elif action == "compile_cdq_xxs":
        res = sprint_compile_cdq_xxs.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v1"),
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf"),
            n_cal=(512 if cal_seqs is None else cal_seqs),
        )
    elif action == "probe_e18a":
        res = sprint_probe_e18a.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            nagi_gguf=(gguf or "/results/compile_cdq_xxs_v5/Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf"),
        )
    elif action == "compile_cdq_v2_h100":
        res = sprint_compile_cdq_v2_h100.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-v2.gguf"),
            n_cal=(512 if cal_seqs is None else cal_seqs),
        )
    elif action == "eval_v2_single_h200":
        eff_tasks = tasks if (tasks and tasks != "math,json") else "he,mmlu,json,math"
        res = sprint_eval_v2_single_h200.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf,
            tasks=eff_tasks,
            parallel=(64 if parallel is None else parallel),
            math_max_tokens=(2048 if math_max_tokens is None else math_max_tokens),
            mmlu_max_tokens=(1024 if mmlu_max_tokens is None else mmlu_max_tokens),
        )
    elif action == "compile_e18c_h100":
        res = sprint_compile_e18c_h100.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e18c.gguf"),
            n_cal=(512 if cal_seqs is None else cal_seqs),
        )
    elif action in ("pooled_eval_v2_h200", "pooled_eval_v2_full_h200"):
        eff_tasks = tasks if (tasks and tasks != "math,json") else "math,mmlu,he,json"
        eff_par = 96 if parallel is None else parallel
        eff_ctx = 10240 if ctx_size is None else ctx_size
        eff_math_tok = 8192 if math_max_tokens is None else math_max_tokens
        eff_mmlu_tok = 8192 if mmlu_max_tokens is None else mmlu_max_tokens
        eff_temp = 0.0 if temperature is None else temperature
        eff_top_k = (1 if eff_temp == 0.0 else 40) if top_k is None else top_k
        default_ws = 4200
        res = sprint_pooled_eval_v2_h200.remote(
            job=job, bundle_b64=b64, gguf=gguf, parallel=eff_par, threads_http=16,
            ctx_size=eff_ctx, math_max_tokens=eff_math_tok, mmlu_max_tokens=eff_mmlu_tok,
            he_max_tokens=he_max_tokens, json_max_tokens=json_max_tokens,
            tasks=eff_tasks, math_start=math_start, math_end=math_end,
            n_samples=n_samples, seed_start=seed_start, skip_json=skip_json,
            temperature=eff_temp, top_p=top_p, top_k=eff_top_k,
            work_s=(default_ws if work_s is None else work_s),
        )
    elif action == "prep_v3_cpu":
        res = sprint_prep_v3_cpu.remote(
            job=job, bundle_b64=b64, fw_docs=fw_docs, fw_skip=fw_skip,
        )
    elif action == "prep_v3_gpu_h200":
        eff_cpu_dir = (cpu_dir or prep_dir).strip()
        if not eff_cpu_dir:
            raise ValueError("--cpu-dir (or --prep-dir) must be non-empty for action='prep_v3_gpu_h200'")
        res = sprint_prep_v3_gpu_h200.remote(
            job=job, bundle_b64=b64, cpu_dir=eff_cpu_dir,
            cal_seqs=(1536 if cal_seqs is None else cal_seqs),
            seq_len=(1024 if seq_len is None else seq_len), val64_dir=val64_dir, parallel=(64 if parallel is None else parallel),
        )
    elif action == "e19_stage2_h100":
        eff_prep = prep_dir.strip()
        if not eff_prep:
            raise ValueError("--prep-dir must be non-empty for action='e19_stage2_h100'")
        res = sprint_e19_stage2_h100.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep,
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf"),
            n_cal=(1024 if cal_seqs is None else cal_seqs),
            shrinkage_eta=shrinkage_eta, cdq_passes=cdq_passes, fw_frac=fw_frac,
            work_s=(1320 if work_s is None else work_s),
        )
    elif action == "e19_stage3_h200":
        eff_prep = prep_dir.strip()
        eff_s1a = (s1a_gguf or src_gguf).strip()
        if not eff_prep:
            raise ValueError("--prep-dir must be non-empty for action='e19_stage3_h200'")
        if not eff_s1a:
            raise ValueError("--s1a-gguf must be non-empty for action='e19_stage3_h200'")
        res = sprint_e19_stage3_h200.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep, s1a_gguf=eff_s1a,
            unsloth_gguf=(default_unsloth_xxs if unsloth_gguf is None else unsloth_gguf),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf"),
            val64_dir=val64_dir,
            steps=(92 if steps is None else steps),
            grad_accum=grad_accum, micro_bs=micro_bs,
            lr_scale=(1.5e-4 if lr_scale is None else lr_scale),
            lr_norm=(4.0e-5 if lr_norm is None else lr_norm),
            alpha_skew=alpha_skew,
            rkl_weight=(0.35 if rkl_weight is None else rkl_weight),
            tau0=tau0, huber_delta=huber_delta, beta_tail=(0.50 if beta_tail is None else beta_tail),
            lambda_margin=lambda_margin, lambda_beta=lambda_beta,
            ctrl_weight=ctrl_weight,
            eval_every=(23 if eval_every is None else eval_every),
            sweep_seqs=sweep_seqs, skip_smoke=skip_smoke,
            work_s=(2800 if work_s is None else work_s),
        )
    elif action == "e19_stage23_h200":
        eff_prep = prep_dir.strip()
        if not eff_prep:
            raise ValueError("--prep-dir must be non-empty for action='e19_stage23_h200'")
        res = sprint_e19_stage23_h200.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep,
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf"),
            val64_dir=val64_dir,
            n_cal=(1024 if cal_seqs is None else cal_seqs),
            shrinkage_eta=shrinkage_eta, cdq_passes=cdq_passes, fw_frac=fw_frac,
            steps=(92 if steps is None else steps),
            grad_accum=grad_accum, micro_bs=micro_bs,
            lr_scale=(1.5e-4 if lr_scale is None else lr_scale),
            lr_norm=(4.0e-5 if lr_norm is None else lr_norm),
            alpha_skew=alpha_skew,
            rkl_weight=(0.35 if rkl_weight is None else rkl_weight),
            tau0=tau0, huber_delta=huber_delta, beta_tail=(0.50 if beta_tail is None else beta_tail),
            lambda_margin=lambda_margin, lambda_beta=lambda_beta,
            ctrl_weight=ctrl_weight,
            eval_every=(23 if eval_every is None else eval_every),
            sweep_seqs=sweep_seqs, skip_smoke=skip_smoke,
            work_s=(2800 if work_s is None else work_s),
        )
    elif action == "e20_canary_h200":
        eff_s1a = (s1a_gguf or src_gguf).strip() or "/results/e19_stage23_v1/stage2_s1a/Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf"
        eff_e19 = (gguf or e19_gguf).strip()
        eff_par = 32 if parallel is None else parallel
        eff_ctx = 3584 if ctx_size is None else ctx_size
        eff_max = 2560 if math_max_tokens is None else math_max_tokens
        eff_top_k = 40 if top_k is None else top_k
        res = sprint_e20_canary_h200.remote(
            job=job, bundle_b64=b64, s1a_gguf=eff_s1a, e19_gguf=eff_e19,
            norm_scale=norm_scale, max_tokens=eff_max, ctx_size=eff_ctx,
            parallel=eff_par, top_k=eff_top_k, skip_step0b=skip_step0b,
            work_s=(720 if work_s is None else work_s),
        )
    elif action == "e20_onpolicy_prep_h200":
        eff_student = (student_gguf or src_gguf or gguf).strip()
        if not eff_student:
            raise ValueError("--student-gguf (or --src-gguf/--gguf) must be non-empty for action='e20_onpolicy_prep_h200'")
        res = sprint_e20_onpolicy_prep_h200.remote(
            job=job, bundle_b64=b64, student_gguf=eff_student,
            prep_dir=(prep_dir or "e19_prep_v3_gpu"),
            cpu_dir=(cpu_dir or "e19_prep_v3_cpu_v2"),
            target_seqs=target_seqs, raw_prompts=raw_prompts, seq_len=(1024 if seq_len is None else seq_len),
            n_predict=n_predict, parallel=(96 if parallel is None else parallel),
            top_k=(40 if top_k is None else top_k),
            work_s=(900 if work_s is None else work_s),
        )
    elif action in ("e20_stage2_h200", "e21_stage2_h200"):
        eff_prep = (prep_dir or "e19_prep_v3_gpu").strip()
        eff_dst = (
            ("" if action == "e21_stage2_h200" else "Muse-Glimmer-1.5-30B-Nagi-E20-S2.gguf")
            if dst_name is None
            else dst_name
        )
        res = sprint_e20_stage2_h200.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep,
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=eff_dst,
            plan=plan,
            n_cal=(1024 if cal_seqs is None else cal_seqs),
            shrinkage_eta=shrinkage_eta, cdq_passes=cdq_passes, fw_frac=fw_frac,
            enable_vo_gauge=enable_vo_gauge, vo_gauge_layers=vo_gauge_layers,
            work_s=(1050 if work_s is None else work_s),
        )
    elif action in ("e20_stage3_h200", "e21_stage3_h200"):
        eff_prep = prep_dir.strip()
        eff_s1a = (s1a_gguf or src_gguf).strip()
        if not eff_prep:
            raise ValueError("--prep-dir must be non-empty for action='e20_stage3_h200'")
        if not eff_s1a:
            raise ValueError("--s1a-gguf (or --src-gguf) must be non-empty for action='e20_stage3_h200'")
        res = sprint_e20_stage3_h200.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep, s1a_gguf=eff_s1a,
            onpolicy_dir=onpolicy_dir,
            unsloth_gguf=(default_unsloth_xxs if unsloth_gguf is None else unsloth_gguf),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf"),
            val64_dir=val64_dir,
            steps=(120 if steps is None else steps),
            grad_accum=grad_accum, micro_bs=micro_bs,
            lr_scale=(1.5e-4 if lr_scale is None else lr_scale),
            lr_norm=(1.5e-5 if lr_norm is None else lr_norm),
            wd_prox=wd_prox, max_rel_drift=max_rel_drift,
            fkl_off_weight=fkl_off_weight, jsd4_off_weight=jsd4_off_weight,
            fkl_on_weight=fkl_on_weight, srkl_on_weight=srkl_on_weight,
            alpha_skew=alpha_skew, tau0=tau0, huber_delta=huber_delta,
            beta_tail=(0.35 if beta_tail is None else beta_tail),
            tail_target=tail_target,
            beta_tail_fkl=beta_tail_fkl, tau0_fkl=tau0_fkl,
            beta_tail_jsd4=beta_tail_jsd4, tau0_jsd4=tau0_jsd4,
            lambda_margin=lambda_margin, margin_cap=margin_cap,
            lambda_beta_tgt=lambda_beta_tgt, lambda_beta_floor=lambda_beta_floor,
            delta_beta=delta_beta,
            beta_target_offset=beta_target_offset, beta_target_cap=beta_target_cap,
            beta_upper=((0.994 if action == "e21_stage3_h200" else 1.015) if beta_upper is None else beta_upper),
            onpolicy_domains=onpolicy_domains,
            longcot_dir=longcot_dir, val_long_dir=val_long_dir,
            ctrl_weight=ctrl_weight,
            eval_every=(30 if eval_every is None else eval_every),
            sweep_seqs=sweep_seqs,
            polyak_every=polyak_every, polyak_sweep_seqs=polyak_sweep_seqs,
            polyak_mults=polyak_mults,
            skip_polyak=skip_polyak, skip_smoke=skip_smoke,
            work_s=(3900 if work_s is None else work_s),
        )
    elif action in ("e21_longcot_prep", "e21_longcot_prep_h200"):
        eff_gguf = (gguf or student_gguf or src_gguf).strip()
        if not eff_gguf:
            raise ValueError("--gguf (or --student-gguf/--src-gguf) must be non-empty for mode='e21_longcot_prep'")
        res = sprint_e21_longcot_prep_h200.remote(
            job=job, bundle_b64=b64, gguf=eff_gguf,
            bf16_dir=(bf16_dir or "/results/cache/glimmer_ggufs"),
            prep_dir=(prep_dir or "e19_prep_v3_gpu"),
            n_train=n_train, n_val=n_val,
            seq_len=(2048 if seq_len is None else seq_len),
            min_gen_tok=min_gen_tok,
            temperature=(0.2 if temperature is None else temperature),
            parallel=(64 if parallel is None else parallel),
            reasoning_effort=reasoning_effort,
            ood_suite=ood_suite,
            unsloth_gguf=("" if unsloth_gguf is None else unsloth_gguf),
            work_s=(1620 if work_s is None else work_s),
        )
    elif action in ("e21_ood_gate", "e21_ood_gate_h200"):
        eff_gguf = (gguf or src_gguf).strip()
        if not eff_gguf:
            raise ValueError("--gguf (or --src-gguf) must be non-empty for mode='e21_ood_gate'")
        res = sprint_e21_ood_gate_h200.remote(
            job=job, bundle_b64=b64, gguf=eff_gguf,
            prep_dir=(prep_dir or "e19_prep_v3_gpu"),
            val_long_dir=val_long_dir,
            unsloth_ood_summary=unsloth_ood_summary,
            s3_summary=s3_summary,
            suite_cache=suite_cache,
            longcot_prompts=longcot_prompts,
            bf16_dir=bf16_dir,
            skip_val_eval=skip_val_eval,
            beta_upper=(0.994 if beta_upper is None else beta_upper),
            parallel=(48 if parallel is None else parallel),
            max_tokens=(4096 if max_tokens is None else max_tokens),
            work_s=(1050 if work_s is None else work_s),
        )
    elif action == "e20_stage23_h200":
        e21_only_flags = [
            name
            for name, active in (
                ("enable_vo_gauge", bool(enable_vo_gauge)),
                ("longcot_dir", bool(longcot_dir.strip())),
                ("val_long_dir", bool(val_long_dir.strip())),
                ("onpolicy_domains", bool(onpolicy_domains.strip())),
                ("tail_target", tail_target != "jsd4"),
                ("polyak_every", polyak_every > 0),
            )
            if active
        ]
        if e21_only_flags:
            raise ValueError(
                f"Legacy action='e20_stage23_h200' does not support E21-only flags {e21_only_flags}; "
                "use action='e21_stage2_h200' + action='e21_stage3_h200' instead."
            )
        eff_prep = prep_dir.strip()
        if not eff_prep:
            raise ValueError("--prep-dir must be non-empty for action='e20_stage23_h200'")
        res = sprint_e20_stage23_h200.remote(
            job=job, bundle_b64=b64, prep_dir=eff_prep, onpolicy_dir=onpolicy_dir,
            stage2_gguf=(src_gguf or default_unsloth_xxs),
            dst_name=(dst_name or "Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf"),
            plan=plan, val64_dir=val64_dir,
            n_cal=(1024 if cal_seqs is None else cal_seqs),
            shrinkage_eta=shrinkage_eta, cdq_passes=cdq_passes, fw_frac=fw_frac,
            steps=(120 if steps is None else steps),
            grad_accum=grad_accum, micro_bs=micro_bs,
            lr_scale=(1.5e-4 if lr_scale is None else lr_scale),
            lr_norm=(1.5e-5 if lr_norm is None else lr_norm),
            wd_prox=wd_prox, max_rel_drift=max_rel_drift,
            fkl_off_weight=fkl_off_weight, jsd4_off_weight=jsd4_off_weight,
            fkl_on_weight=fkl_on_weight, srkl_on_weight=srkl_on_weight,
            alpha_skew=alpha_skew, tau0=tau0, huber_delta=huber_delta,
            beta_tail=(0.35 if beta_tail is None else beta_tail),
            lambda_margin=lambda_margin, margin_cap=margin_cap,
            lambda_beta_tgt=lambda_beta_tgt, lambda_beta_floor=lambda_beta_floor,
            delta_beta=delta_beta, ctrl_weight=ctrl_weight,
            eval_every=(30 if eval_every is None else eval_every),
            sweep_seqs=sweep_seqs, skip_polyak=skip_polyak, skip_smoke=skip_smoke,
            work_s=(3420 if work_s is None else work_s),
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2), flush=True)
