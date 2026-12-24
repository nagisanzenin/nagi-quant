"""Cost-optimal hardware-matched Modal runner for Nagi-Apex v1 (Track A, Muse-Glimmer-1.5-30B).

Reuses the exact cached `spin_image` (ghcr.io/ggml-org/llama.cpp:full-cuda + torch 2.6.0 -> 0s build!).
Cost-optimization guard:
  - CPU-only 16c-64G container (~$1.27/hr) for Stage 2A stock `llama-quantize` candidate bank (~$0.40!).
  - 1x H200 (4.8 TB/s, lowest $/token on 30B!) for memory-bandwidth-bound GPU stages + eval.
  - Strict server-side timeout, max_containers=1, retries=0, single_use_containers=True, replay guard.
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

APP_NAME = "nagi-apex-glimmer"
VOLUME_NAME = "unilut3-results"

PROJECT_ITEMS = [
    "src/nagi_quant/__init__.py",
    "src/nagi_quant/eval_harness.py",
    "src/nagi_quant/gguf_codecs.py",
    "src/nagi_quant/post_rco_codecs.py",
    "src/nagi_quant/run_post_rco.py",
    "src/nagi_quant/apex_ldlq.py",
    "src/nagi_quant/run_apex.py",
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Exact same image definition as modal_post_rco.py -> 0s rebuild!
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
            p.wait(timeout=30)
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
    cpu=8.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=1500,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_prep(job: str, bundle_b64: str, cal_seqs: int = 1024, im_chunks: int = 96, reuse_corpus: str = "") -> Dict[str, object]:
    rc = f" --reuse-corpus '{reuse_corpus}'" if reuse_corpus else ""
    cmd = f"python -m nagi_quant.run_apex prep --out $OUT --cache /results/cache --cal-seqs {cal_seqs} --seq-len 1024 --im-chunks {im_chunks}{rc}"
    return _exec_bounded(job, bundle_b64, cmd, 1380, "H200-8c-64G-apex-prep")


@app.function(
    image=spin_image,
    cpu=16.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=2700,
    startup_timeout=240,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_cand_bank(job: str, bundle_b64: str, prep_dir: str, threads: int = 16, reuse_bank: str = "") -> Dict[str, object]:
    rb = f" --reuse-bank '{reuse_bank}'" if reuse_bank else ""
    cmd = f"python -m nagi_quant.run_apex cand-bank --out $OUT --prep-dir /results/{prep_dir} --threads {threads}{rb}"
    return _exec_bounded(job, bundle_b64, cmd, 2550, "CPU-16c-64G-apex-cand-bank")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=8.0,
    memory=98304,
    volumes={"/results": vol},
    timeout=1380,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_evopress(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    bank_dir: str,
    target_gib: float = 10.65,
    evo_seconds: float = 660.0,
    max_gens: int = 180,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex evopress --out $OUT --prep-dir /results/{prep_dir} "
        f"--bank-dir /results/{bank_dir} --target-gib {target_gib} --evo-seconds {evo_seconds} --max-gens {max_gens} --lam 6"
    )
    return _exec_bounded(job, bundle_b64, cmd, 1260, "H200-8c-96G-apex-evopress")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/results": vol},
    timeout=1800,
    startup_timeout=180,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_qep_ldlq(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str,
    n_cal: int = 128,
    alpha_qep: float = 0.50,
    embd_out_override: str = "",
) -> Dict[str, object]:
    eo = f" --embd-out-override '{embd_out_override}'" if embd_out_override else ""
    cmd = (
        f"python -m nagi_quant.run_apex qep-ldlq --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --n-cal {n_cal} --alpha-qep {alpha_qep}{eo}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 1680, "H200-8c-64G-apex-qep-ldlq")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=940,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_post_rco(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    src_gguf: str,
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    steps: int = 100,
    polish_steps: int = 20,
) -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_apex post-rco --out $OUT --prep-dir /results/{prep_dir} "
        f"--src-gguf '{src_gguf}' --dst-name '{dst_name}' --steps {steps} --polish-steps {polish_steps} "
        f"--grad-accum 4 --lr-scale 2.5e-4 --lr-norm 8e-5 --lambda-margin 0.20 --margin-cap 2.0 "
        f"--sweep-seqs 16 --pareto-guard"
    )
    return _exec_bounded(job, bundle_b64, cmd, 860, "H200-4c-48G-apex-post-rco")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=49152,
    volumes={"/results": vol},
    timeout=2040,
    startup_timeout=120,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_build(
    job: str,
    bundle_b64: str,
    prep_dir: str,
    stage2_gguf: str,
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    n_cal: int = 160,
    fw_frac: float = 0.75,
    alpha_qep: float = 0.35,
    kv_to_q8: bool = True,
    steps: int = 80,
    polish_steps: int = 16,
) -> Dict[str, object]:
    kv_flag = " --kv-to-q8" if kv_to_q8 else ""
    cmd = (
        f"python -m nagi_quant.run_apex apex-build --out $OUT --prep-dir /results/{prep_dir} "
        f"--stage2-gguf '{stage2_gguf}' --dst-name '{dst_name}' --n-cal {n_cal} --fw-frac {fw_frac} "
        f"--alpha-qep {alpha_qep}{kv_flag} --steps {steps} --polish-steps {polish_steps} "
        f"--grad-accum 4 --lr-scale 2e-4 --lr-norm 7e-5 --lambda-margin 0.20 --margin-cap 2.0 --sweep-seqs 16"
    )
    return _exec_bounded(job, bundle_b64, cmd, 1920, "H200-4c-48G-apex-build")


@app.function(
    image=spin_image,
    gpu="H200",
    cpu=4.0,
    memory=32768,
    volumes={"/results": vol},
    timeout=1160,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def apex_eval(job: str, bundle_b64: str, specs: str, reasoning_effort: str = "low") -> Dict[str, object]:
    cmd = (
        f"python -m nagi_quant.run_post_rco eval --out $OUT --cache /results/cache "
        f"--specs '{specs}' --reasoning-effort {reasoning_effort}"
    )
    return _exec_bounded(job, bundle_b64, cmd, 1110, "H200-4c-32G-apex-eval")


@app.local_entrypoint()
def main(
    action: str,
    job: str,
    prep_dir: str = "apex_prep_v1",
    bank_dir: str = "apex_cand_bank_v1",
    stage2_gguf: str = "",
    src_gguf: str = "",
    dst_name: str = "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf",
    specs: str = "",
    cal_seqs: int = 1024,
    im_chunks: int = 96,
    reuse_corpus: str = "",
    reuse_bank: str = "",
    target_gib: float = 10.65,
    evo_seconds: float = 660.0,
    max_gens: int = 180,
    n_cal: int = 160,
    fw_frac: float = 0.75,
    alpha_qep: float = 0.35,
    kv_to_q8: bool = True,
    embd_out_override: str = "",
    steps: int = 80,
    polish_steps: int = 16,
    repo_id: str = "",
    path_in_repo: str = "",
    readme_file: str = "",
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    b64 = base64.b64encode(_build_bundle(repo_root)).decode("ascii")
    if action == "prep":
        res = apex_prep.remote(job=job, bundle_b64=b64, cal_seqs=cal_seqs, im_chunks=im_chunks, reuse_corpus=reuse_corpus)
    elif action == "cand_bank":
        res = apex_cand_bank.remote(job=job, bundle_b64=b64, prep_dir=prep_dir, reuse_bank=reuse_bank)
    elif action == "evopress":
        res = apex_evopress.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, bank_dir=bank_dir,
            target_gib=target_gib, evo_seconds=evo_seconds, max_gens=max_gens,
        )
    elif action == "qep_ldlq":
        res = apex_qep_ldlq.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, stage2_gguf=stage2_gguf,
            n_cal=n_cal, alpha_qep=alpha_qep, embd_out_override=embd_out_override,
        )
    elif action == "post_rco":
        res = apex_post_rco.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, src_gguf=src_gguf,
            dst_name=dst_name, steps=steps, polish_steps=polish_steps,
        )
    elif action == "build":
        res = apex_build.remote(
            job=job, bundle_b64=b64, prep_dir=prep_dir, stage2_gguf=stage2_gguf,
            dst_name=dst_name, n_cal=n_cal, fw_frac=fw_frac, alpha_qep=alpha_qep,
            kv_to_q8=kv_to_q8, steps=steps, polish_steps=polish_steps,
        )
    elif action == "eval":
        res = apex_eval.remote(job=job, bundle_b64=b64, specs=specs)
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(res, indent=2), flush=True)
