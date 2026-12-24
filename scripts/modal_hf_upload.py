"""Zero-disk, low-cost Modal CPU-only (2c-4G, <$0.02) uploader from Modal Volume straight to Hugging Face.

Reads HF_TOKEN strictly via `modal.Secret.from_local_environ(["HF_TOKEN"])` — never passes tokens in args/logs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "nagi-apex-hf-upload"
VOLUME_NAME = "unilut3-results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

upload_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.27.0", "hf_transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=4096,
    volumes={"/results": vol},
    secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])],
    timeout=600,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def upload_gguf_and_card(
    job: str,
    gguf_vol_path: str,
    repo_id: str,
    path_in_repo: str,
    readme_text: str,
) -> dict:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)

    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    src = Path(gguf_vol_path)
    assert src.exists(), f"Missing {src}"
    api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release {path_in_repo} (Nagi-Apex SOTA 2-bit GGUF)",
    )
    api.upload_file(
        path_or_fileobj=readme_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload verified Nagi-Apex SOTA model card & benchmark receipts",
    )
    res = {
        "status": "ok",
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "bytes": src.stat().st_size,
        "gib": round(src.stat().st_size / (1024**3), 4),
        "wall_s": round(time.time() - t0, 2),
    }
    (out / "status.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    job: str,
    gguf_vol_path: str,
    repo_id: str,
    path_in_repo: str,
    readme_file: str,
) -> None:
    readme_text = Path(readme_file).read_text(encoding="utf-8")
    res = upload_gguf_and_card.remote(
        job=job,
        gguf_vol_path=gguf_vol_path,
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        readme_text=readme_text,
    )
    print(json.dumps(res, indent=2), flush=True)
