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
from typing import Dict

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
        for item in PROJECT_ITEMS:
            p = repo_root / item
            tf.add(p, arcname=str(p.relative_to(repo_root)))
    return buf.getvalue()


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

    (out / "compute.json").write_text(
        json.dumps({"wall_s": round(time.time() - t0, 2), "hardware": hw_label, "work_s": work_s}),
        encoding="utf-8",
    )
    (out / "status.json").write_text(json.dumps(status), encoding="utf-8")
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
        f"python3 -m nagi_quant.run_sprint probe-e18a --out \"$OUT\" "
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
    timeout=3000,
    startup_timeout=45,
    retries=0,
    max_containers=1,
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
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 1,
    reasoning_effort: str = "low",
    work_s: int = 2600,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint pooled-eval-v2 --out $OUT --cache /results/cache "
        f"--gguf '{gguf}' --parallel {parallel} --threads-http {threads_http} "
        f"--ctx-size {ctx_size} --math-max-tokens {math_max_tokens} --mmlu-max-tokens {mmlu_max_tokens} "
        f"--he-max-tokens {he_max_tokens} --json-max-tokens {json_max_tokens} "
        f"--tasks '{tasks}' --n-samples {n_samples} --temperature {temperature} --top-p {top_p} --top-k {top_k} "
        f"--reasoning-effort '{reasoning_effort}'"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s=min(work_s, 2820), hw_label="H200-2c-24G-pooled-eval-v2", omp_threads=2)


@app.local_entrypoint()
def main(
    action: str,
    job: str,
    unsloth_gguf: str = "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf",
    stage3_gguf: str = "/results/nagi_apex_pareto_v1/stage3/Muse-Glimmer-1.5-30B-Nagi-Apex-Stage3.gguf",
    stage4_gguf: str = "/results/nagi_apex_postrco_v1/Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    n_math: int = 64,
    cal_seqs: int = 384,
    prep_dir: str = "",
    src_gguf: str = "",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    steps: int = 80,
    polish_steps: int = 16,
    ctrl_weight: float = 2.5,
    rkl_weight: float = 0.0,
    freeze_output_norm: bool = False,
    lr_scale: float = 2.0e-4,
    lr_norm: float = 5.0e-5,
    gguf: str = "",
    shard: str = "math_a",
    tasks: str = "math,json",
    unsloth_tasks: str = "",
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    parallel: int = 64,
    unsloth_math: int = 0,
    work_s: int = 1000,
    math_start: int = 0,
    math_end: int = 0,
    math_ranges: str = "",
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    ctx_size: int = 10240,
    he_max_tokens: int = 8192,
    json_max_tokens: int = 8192,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    b64 = base64.b64encode(_build_bundle(repo_root)).decode("ascii")
    if action == "gate0":
        res = sprint_gate0.remote(
            job=job, bundle_b64=b64, unsloth_gguf=unsloth_gguf,
            stage3_gguf=stage3_gguf, stage4_gguf=stage4_gguf, n_math=n_math,
        )
    elif action == "jinja_prep":
        res = sprint_jinja_prep.remote(job=job, bundle_b64=b64, cal_seqs=cal_seqs)
    elif action == "jinja_postrco":
        res = sprint_jinja_postrco.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, src_gguf=src_gguf,
            dst_name=dst_name, steps=steps, polish_steps=polish_steps, ctrl_weight=ctrl_weight,
            rkl_weight=rkl_weight, freeze_output_norm=freeze_output_norm,
            lr_scale=lr_scale, lr_norm=lr_norm,
        )
    elif action == "eval_shard":
        ws = 480 if shard in ("math500", "math_tail") else (420 if shard == "he_mmlu_json" else 360)
        res = sprint_eval_shard.remote(job=job, bundle_b64=b64, gguf=gguf, shard=shard, work_s=ws)
    elif action == "eval_xxs_gate":
        res = sprint_eval_xxs_gate.remote(
            job=job, bundle_b64=b64, gguf=gguf, prep_dir=(prep_dir or "sprint_jinja_prep_v2"), n_math=n_math,
        )
    elif action == "eval_a100":
        u_path = "" if unsloth_gguf == "none" else unsloth_gguf
        res = sprint_eval_a100.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path,
            n_math=n_math, tasks=tasks, unsloth_tasks=unsloth_tasks,
            math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
        )
    elif action == "eval_a80":
        u_path = "" if unsloth_gguf == "none" else unsloth_gguf
        res = sprint_eval_a80.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path,
            n_math=n_math, unsloth_math=unsloth_math, tasks=tasks, unsloth_tasks=unsloth_tasks,
            parallel=parallel, math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
            work_s=work_s,
        )
    elif action == "eval_a80_fast":
        res = sprint_eval_a80_fast.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, n_math=n_math, tasks=tasks,
            parallel=parallel, math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
            work_s=min(work_s, 540),
        )
    elif action == "eval_a80_950":
        res = sprint_eval_a80_950.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, n_math=n_math, tasks=tasks,
            parallel=parallel, math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
            work_s=min(work_s, 900),
        )
    elif action == "eval_h200_600":
        u_path = "" if unsloth_gguf == "none" else unsloth_gguf
        res = sprint_eval_h200_600.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, unsloth_gguf=u_path, tasks=tasks, unsloth_tasks=unsloth_tasks,
            math_start=math_start, math_end=math_end, math_ranges=math_ranges, parallel=parallel,
            math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens, work_s=min(work_s, 540),
        )
    elif action == "eval_h200_660":
        res = sprint_eval_h200_660.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, tasks=tasks,
            math_start=math_start, math_end=(math_end or n_math), math_ranges=math_ranges, parallel=parallel,
            math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
            work_s=min(work_s, 600),
        )
    elif action == "eval_h200_720":
        res = sprint_eval_h200_720.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf, tasks=tasks,
            math_start=math_start, math_end=math_end, parallel=parallel,
            math_max_tokens=math_max_tokens, mmlu_max_tokens=mmlu_max_tokens,
            work_s=min(work_s, 660),
        )
    elif action == "probe_xxs":
        res = sprint_probe_xxs.remote(job=job, bundle_b64=b64, prep_dir=(prep_dir or "sprint_jinja_prep_v2"), n_math=n_math)
    elif action == "harmony_stage3":
        res = sprint_harmony_stage3.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "sprint_jinja_prep_v2"),
            stage2_gguf=src_gguf, dst_name=dst_name, eval_math=n_math,
        )
    elif action == "prep_cdq_1m":
        res = sprint_prep_cdq_1m.remote(job=job, bundle_b64=b64, cal_seqs=cal_seqs)
    elif action == "compile_cdq_xxs":
        res = sprint_compile_cdq_xxs.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v1"),
            stage2_gguf=(src_gguf or "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"),
            dst_name=dst_name, n_cal=cal_seqs,
        )
    elif action == "probe_e18a":
        res = sprint_probe_e18a.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            nagi_gguf=(gguf or "/results/compile_cdq_xxs_v5/Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf"),
        )
    elif action == "compile_cdq_v2_h100":
        eff_dst = dst_name if (dst_name and "Apex-IQ2_XS" not in dst_name) else "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-v2.gguf"
        eff_cal = cal_seqs if cal_seqs != 384 else 512
        res = sprint_compile_cdq_v2_h100.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            stage2_gguf=(src_gguf or "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"),
            dst_name=eff_dst,
            n_cal=eff_cal,
        )
    elif action == "eval_v2_single_h200":
        eff_tasks = tasks if (tasks and tasks != "math,json") else "he,mmlu,json,math"
        res = sprint_eval_v2_single_h200.remote(
            job=job, bundle_b64=b64, nagi_gguf=gguf,
            tasks=eff_tasks,
            parallel=(parallel or 64),
            math_max_tokens=(math_max_tokens or 2048),
            mmlu_max_tokens=(mmlu_max_tokens or 1024),
        )
    elif action == "compile_e18c_h100":
        eff_dst = dst_name if (dst_name and "Apex-IQ2_XS" not in dst_name) else "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e18c.gguf"
        eff_cal = cal_seqs if cal_seqs != 384 else 512
        res = sprint_compile_e18c_h100.remote(
            job=job, bundle_b64=b64, prep_dir=(prep_dir or "prep_cdq_1m_v2"),
            stage2_gguf=(src_gguf or "/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"),
            dst_name=eff_dst,
            n_cal=eff_cal,
        )
    elif action == "pooled_eval_v2_h200":
        eff_tasks = tasks if (tasks and tasks != "math,json") else "math,mmlu,he,json"
        eff_par = parallel if parallel != 64 else 96
        eff_math_tok = math_max_tokens if math_max_tokens != 2048 else 8192
        eff_mmlu_tok = mmlu_max_tokens if mmlu_max_tokens != 1024 else 8192
        eff_top_k = 1 if temperature == 0.0 else 40
        res = sprint_pooled_eval_v2_h200.remote(
            job=job, bundle_b64=b64, gguf=gguf, parallel=eff_par, threads_http=16,
            ctx_size=ctx_size, math_max_tokens=eff_math_tok, mmlu_max_tokens=eff_mmlu_tok,
            he_max_tokens=he_max_tokens, json_max_tokens=json_max_tokens,
            tasks=eff_tasks, n_samples=n_samples, temperature=temperature, top_p=top_p, top_k=eff_top_k,
            work_s=(work_s if work_s != 1000 else 2600),
        )
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2), flush=True)
