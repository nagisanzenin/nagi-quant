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


def _exec_bounded(job: str, bundle_b64: str, cmd: str, work_s: int, hw_label: str) -> Dict[str, object]:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists (replay guard)"}
    out.mkdir(parents=True)

    root = Path("/root/proj")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle_b64)), mode="r:gz") as tf:
        tf.extractall(root)

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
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
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint jinja-postrco --out $OUT --prep-dir /results/{prep_dir} "
        f"--cache /results/cache --src-gguf '{src_gguf}' --dst-name '{dst_name}' "
        f"--steps {steps} --polish-steps {polish_steps} --grad-accum 4 "
        f"--lr-scale 2.0e-4 --lr-norm 5e-5 --lambda-margin 0.25 --margin-cap 2.0 --ctrl-weight {ctrl_weight} --sweep-seqs 16"
    )
    return _exec_bounded(job, bundle_b64, cmd, 820, "H200-4c-48G-jinja-postrco")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=635,
    startup_timeout=45,
    retries=0,
    max_containers=4,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def sprint_eval_shard(job: str, bundle_b64: str, gguf: str, shard: str, reasoning_effort: str = "low", work_s: int = 590) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_sprint eval-shard --out $OUT --cache /results/cache "
        f"--gguf '{gguf}' --shard {shard} --reasoning-effort {reasoning_effort}"
    )
    return _exec_bounded(job, bundle_b64, cmd, work_s, f"H200-4c-32G-shard-{shard}")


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
    gguf: str = "",
    shard: str = "math_a",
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
        )
    elif action == "eval_shard":
        ws = 590 if shard == "math500" else (530 if shard == "he_mmlu_json" else 420)
        res = sprint_eval_shard.remote(job=job, bundle_b64=b64, gguf=gguf, shard=shard, work_s=ws)
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2), flush=True)
