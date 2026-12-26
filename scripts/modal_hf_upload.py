"""Zero-disk, low-cost Modal CPU-only (2c-4G, <$0.02) uploader from Modal Volume straight to Hugging Face.

Reads HF_TOKEN strictly via `modal.Secret.from_local_environ(["HF_TOKEN"])` — never passes tokens in args/logs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "nagi-hf-upload"
VOLUME_NAME = "unilut3-results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

upload_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.27.0", "hf_transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "0"})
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
    figure_bytes: bytes = b"",
    figure_path_in_repo: str = "assets/benchmark_iq2_xxs.png",
    commit_message: str = "",
) -> dict:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)

    from huggingface_hub import CommitOperationAdd, HfApi

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    src = Path(gguf_vol_path)
    assert src.exists(), f"Missing {src}"
    if figure_path_in_repo:
        readme_text = readme_text.replace(
            "(figures/e20_nagi_iq2_xxs_benchmark.png)",
            f"({figure_path_in_repo})",
        )
    ops = [
        CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=str(src)),
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")),
    ]
    if figure_bytes:
        ops.append(CommitOperationAdd(path_in_repo=figure_path_in_repo, path_or_fileobj=figure_bytes))
    msg = commit_message.strip() or f"Release {path_in_repo} + updated Model Card & benchmark chart"
    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=msg,
    )
    res = {
        "status": "ok",
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "commit_message": msg,
        "uploaded_figure": bool(figure_bytes),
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
    figure_file: str = "",
    figure_path_in_repo: str = "assets/benchmark_iq2_xxs.png",
    commit_message: str = "",
) -> None:
    readme_text = Path(readme_file).read_text(encoding="utf-8")
    figure_bytes = Path(figure_file).read_bytes() if figure_file else b""
    res = upload_gguf_and_card.remote(
        job=job,
        gguf_vol_path=gguf_vol_path,
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        readme_text=readme_text,
        figure_bytes=figure_bytes,
        figure_path_in_repo=figure_path_in_repo,
        commit_message=commit_message,
    )
    print(json.dumps(res, indent=2), flush=True)
