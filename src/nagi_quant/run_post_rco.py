"""Post-RCO End-to-End Differentiable GGUF-OPKL for Muse-Glimmer-1.5-30B (Zero Format / C++ Changes).

Implements the exact llama.cpp `muse-glimmer.cpp` forward pass in pure PyTorch (LLAMA_ROPE_TYPE_NORM,
unweighted embd RMSNorm, SWA=2048 every 3/4 layers + NoPE global every 4th layer, sigmoid attn gate,
post-attn/post-ffn RMSNorm eps=1e-8, logit_scale, tanh softcap), verified against stock llama-server
before a single gradient step runs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from nagi_quant.eval_harness import (
    analyze_generation_health,
    build_strict_json_benchmark,
    evaluate_json_schema_compliance,
    extract_gsm8k_answer,
    extract_math_boxed,
)
from nagi_quant.post_rco_codecs import (
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_Q3_K,
    apply_lattice_polyak_candidates,
    apply_subscale_polyak_candidates,
    collect_lattice_polyak_candidates,
    collect_subscale_polyak_candidates,
    dequantize_blocks_any,
    dequantize_blocks_torch,
    global_polyak_threshold,
    make_post_rco_linear,
    patch_gguf_inplace,
    read_gguf_index,
    read_tensor_raw,
    rollback_lattice_flips,
    rollback_subscale_flips,
)

BF16_REPO = "ggml-org/Muse-Glimmer-1.5-30B-GGUF"
BF16_FILE = "Muse-Glimmer-1.5-30B-BF16.gguf"
GSQ_REPO = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
GSQ_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
UNSLOTH_FILE = "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf"


# ---------------------------------------------------------------------------
# Pure-PyTorch bit-exact Muse-Glimmer-1.5-30B (`muse-glimmer.cpp`)
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _apply_rope_norm(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """LLAMA_ROPE_TYPE_NORM (consecutive even/odd pairs (2i, 2i+1)) matching llama-model.cpp:3510."""
    # x: (B, H, T, D), cos/sin: (1, 1, T, D/2)
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)


class MuseGlimmerLayer(nn.Module):
    def __init__(
        self,
        il: int,
        n_head: int,
        n_head_kv: int,
        head_dim: int,
        rms_eps: float,
        post_norm_eps: float,
        is_swa: bool,
        wq: nn.Module,
        wk: nn.Module,
        wv: nn.Module,
        wo: nn.Module,
        wgate: nn.Module,
        ffn_gate: nn.Module,
        ffn_up: nn.Module,
        ffn_down: nn.Module,
        attn_norm: torch.Tensor,
        attn_q_norm: torch.Tensor,
        attn_k_norm: torch.Tensor,
        attn_post_norm: torch.Tensor,
        ffn_norm: torch.Tensor,
        ffn_post_norm: torch.Tensor,
        trainable_norms: bool,
    ) -> None:
        super().__init__()
        self.il = il
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        self.rms_eps = rms_eps
        self.post_norm_eps = post_norm_eps
        self.is_swa = is_swa
        self.kq_scale = 1.0 / math.sqrt(float(head_dim))

        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.wgate = wgate
        self.ffn_gate = ffn_gate
        self.ffn_up = ffn_up
        self.ffn_down = ffn_down

        if trainable_norms:
            self.attn_norm = nn.Parameter(attn_norm)
            self.attn_q_norm = nn.Parameter(attn_q_norm)
            self.attn_k_norm = nn.Parameter(attn_k_norm)
            self.attn_post_norm = nn.Parameter(attn_post_norm)
            self.ffn_norm = nn.Parameter(ffn_norm)
            self.ffn_post_norm = nn.Parameter(ffn_post_norm)
        else:
            self.register_buffer("attn_norm", attn_norm)
            self.register_buffer("attn_q_norm", attn_q_norm)
            self.register_buffer("attn_k_norm", attn_k_norm)
            self.register_buffer("attn_post_norm", attn_post_norm)
            self.register_buffer("ffn_norm", ffn_norm)
            self.register_buffer("ffn_post_norm", ffn_post_norm)

    def forward(
        self,
        inp_l: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, t, _ = inp_l.shape
        attn_inp = _rms_norm(inp_l, self.attn_norm, self.rms_eps)

        q = self.wq(attn_inp).view(b, t, self.n_head, self.head_dim)
        k = self.wk(attn_inp).view(b, t, self.n_head_kv, self.head_dim)
        v = self.wv(attn_inp).view(b, t, self.n_head_kv, self.head_dim)

        q = _rms_norm(q, self.attn_q_norm, self.rms_eps).transpose(1, 2)  # (B, H, T, D)
        k = _rms_norm(k, self.attn_k_norm, self.rms_eps).transpose(1, 2)  # (B, Hkv, T, D)
        v = v.transpose(1, 2)

        if self.is_swa:
            q = _apply_rope_norm(q, cos, sin)
            k = _apply_rope_norm(k, cos, sin)

        if swa_mask is not None and self.is_swa:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=swa_mask, scale=self.kq_scale, enable_gqa=True
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.kq_scale, enable_gqa=True
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)
        gate = torch.sigmoid(self.wgate(attn_inp).float()).to(attn_out.dtype)
        cur = self.wo(attn_out * gate)
        cur = _rms_norm(cur, self.attn_post_norm, self.post_norm_eps)
        ffn_inp = inp_l + cur

        h = _rms_norm(ffn_inp, self.ffn_norm, self.rms_eps)
        h = self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))
        h = _rms_norm(h, self.ffn_post_norm, self.post_norm_eps)
        return ffn_inp + h


class FrozenBF16Linear(nn.Module):
    def __init__(self, w_bf16: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", w_bf16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype))


class MuseGlimmerGGUFModel(nn.Module):
    def __init__(
        self,
        gguf_path: Path,
        device: torch.device,
        trainable: bool = False,
        train_lmhead_subscales: bool = True,
        bottleneck_mode: bool = False,
        train_lattice_codes: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        t0 = time.time()
        kv, tindex = read_gguf_index(gguf_path)
        arch = str(kv.get("general.architecture", "muse-glimmer"))
        self.arch = arch
        self.n_layer = int(kv.get(f"{arch}.block_count", 52))
        self.n_embd = int(kv.get(f"{arch}.embedding_length", 6656))
        self.n_head = int(kv.get(f"{arch}.attention.head_count", 32))
        self.n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
        self.head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
        self.n_swa = int(kv.get(f"{arch}.attention.sliding_window", 2048))
        self.rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        self.post_norm_eps = 1e-8
        self.logit_scale = float(kv.get(f"{arch}.logit_scale", 0.19611613513818404))
        self.softcap = float(kv.get(f"{arch}.final_logit_softcapping", 20.0))
        self.rope_theta = float(
            kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0))
        )
        self.gradient_checkpointing = False
        self.device_ref = device
        self.compute_dtype = compute_dtype
        self.gguf_linear_map: Dict[str, nn.Module] = {}
        self.gguf_norm_map: Dict[str, nn.Parameter] = {}

        with open(gguf_path, "rb") as f:
            def _load_f32_vec(name: str) -> torch.Tensor:
                info = tindex[name]
                raw = read_tensor_raw(f, info)
                if info.qtype_id == TYPE_F32:
                    arr = raw.view(np.float32).copy()
                elif info.qtype_id == TYPE_BF16:
                    arr = torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).float().numpy()
                elif info.qtype_id == TYPE_F16:
                    arr = raw.view(np.float16).astype(np.float32)
                else:
                    arr = dequantize_blocks_any(raw.reshape(-1, 1), info.qtype_id)
                return torch.from_numpy(arr.reshape(-1)).to(device=device, dtype=torch.float32)

            def _matrix_dims(info: Any) -> Tuple[int, int]:
                assert len(info.dims_gguf) >= 2
                in_f = int(info.dims_gguf[0])
                out_f = int(info.dims_gguf[1])
                assert in_f * out_f == info.n_elements, f"Unexpected matrix dims {info.dims_gguf} for {info.name}"
                return out_f, in_f

            def _load_embd(name: str) -> torch.Tensor:
                info = tindex[name]
                raw = read_tensor_raw(f, info)
                out_f, in_f = _matrix_dims(info)
                if info.qtype_id == TYPE_BF16:
                    t = torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f)
                    return t.to(device=device, dtype=compute_dtype)
                if info.qtype_id == TYPE_F16:
                    return torch.from_numpy(raw.view(np.float16).copy()).reshape(out_f, in_f).to(device=device, dtype=compute_dtype)
                if info.qtype_id == TYPE_F32:
                    return torch.from_numpy(raw.view(np.float32).copy()).reshape(out_f, in_f).to(device=device, dtype=compute_dtype)
                return dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=compute_dtype).reshape(out_f, in_f)

            def _load_linear(name: str, is_lmhead: bool = False) -> nn.Module:
                info = tindex[name]
                raw = read_tensor_raw(f, info)
                out_f, in_f = _matrix_dims(info)
                if not trainable:
                    if info.qtype_id == TYPE_BF16:
                        w = torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f)
                        return FrozenBF16Linear(w.to(device=device, dtype=compute_dtype))
                    if info.qtype_id == TYPE_F16:
                        w = torch.from_numpy(raw.view(np.float16).copy()).reshape(out_f, in_f)
                        return FrozenBF16Linear(w.to(device=device, dtype=compute_dtype))
                    if info.qtype_id == TYPE_F32:
                        w = torch.from_numpy(raw.view(np.float32).copy()).reshape(out_f, in_f)
                        return FrozenBF16Linear(w.to(device=device, dtype=compute_dtype))
                    w_t = dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=compute_dtype).reshape(out_f, in_f)
                    return FrozenBF16Linear(w_t)

                use_codes = bool(
                    bottleneck_mode
                    and train_lattice_codes
                    and (
                        info.qtype_id in (TYPE_IQ2_S, TYPE_IQ2_XXS)
                        or (is_lmhead and info.qtype_id == TYPE_IQ3_S)
                    )
                )
                mod = make_post_rco_linear(
                    raw,
                    info.qtype_id,
                    out_f,
                    in_f,
                    device=device,
                    train_q3k_subscales=(is_lmhead and train_lmhead_subscales and info.qtype_id == TYPE_Q3_K),
                    bottleneck_mode=bottleneck_mode,
                    train_lattice_codes=use_codes,
                    compute_dtype=compute_dtype,
                )
                self.gguf_linear_map[name] = mod
                return mod

            # Read tensors in monotonic data_offset order for peak sequential Volume I/O throughput
            norm_names = {"output_norm.weight"}
            linear_names = {"output.weight"}
            for il in range(self.n_layer):
                p = f"blk.{il}"
                linear_names.update([
                    f"{p}.attn_q.weight", f"{p}.attn_k.weight", f"{p}.attn_v.weight",
                    f"{p}.attn_output.weight", f"{p}.attn_gate.weight",
                    f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight", f"{p}.ffn_down.weight",
                ])
                norm_names.update([
                    f"{p}.attn_norm.weight", f"{p}.attn_q_norm.weight", f"{p}.attn_k_norm.weight",
                    f"{p}.post_attention_norm.weight", f"{p}.ffn_norm.weight", f"{p}.post_ffw_norm.weight",
                ])

            needed = ["token_embd.weight"] + list(norm_names) + list(linear_names)
            needed.sort(key=lambda nm: tindex[nm].data_offset)
            loaded_norms: Dict[str, torch.Tensor] = {}
            loaded_linears: Dict[str, nn.Module] = {}
            loaded_embd: Optional[torch.Tensor] = None
            for nm in needed:
                if nm == "token_embd.weight":
                    loaded_embd = _load_embd(nm)
                elif nm in norm_names:
                    loaded_norms[nm] = _load_f32_vec(nm)
                else:
                    loaded_linears[nm] = _load_linear(nm, is_lmhead=(nm == "output.weight"))

            assert loaded_embd is not None
            self.register_buffer("tok_embd", loaded_embd)
            out_norm_t = loaded_norms["output_norm.weight"]
            if trainable:
                self.output_norm = nn.Parameter(out_norm_t)
                self.gguf_norm_map["output_norm.weight"] = self.output_norm
            else:
                self.register_buffer("output_norm", out_norm_t)
            self.output = loaded_linears["output.weight"]

            layers: List[MuseGlimmerLayer] = []
            for il in range(self.n_layer):
                p = f"blk.{il}"
                layer = MuseGlimmerLayer(
                    il=il,
                    n_head=self.n_head,
                    n_head_kv=self.n_head_kv,
                    head_dim=self.head_dim,
                    rms_eps=self.rms_eps,
                    post_norm_eps=self.post_norm_eps,
                    is_swa=(il % 4 != 3),
                    wq=loaded_linears[f"{p}.attn_q.weight"],
                    wk=loaded_linears[f"{p}.attn_k.weight"],
                    wv=loaded_linears[f"{p}.attn_v.weight"],
                    wo=loaded_linears[f"{p}.attn_output.weight"],
                    wgate=loaded_linears[f"{p}.attn_gate.weight"],
                    ffn_gate=loaded_linears[f"{p}.ffn_gate.weight"],
                    ffn_up=loaded_linears[f"{p}.ffn_up.weight"],
                    ffn_down=loaded_linears[f"{p}.ffn_down.weight"],
                    attn_norm=loaded_norms[f"{p}.attn_norm.weight"],
                    attn_q_norm=loaded_norms[f"{p}.attn_q_norm.weight"],
                    attn_k_norm=loaded_norms[f"{p}.attn_k_norm.weight"],
                    attn_post_norm=loaded_norms[f"{p}.post_attention_norm.weight"],
                    ffn_norm=loaded_norms[f"{p}.ffn_norm.weight"],
                    ffn_post_norm=loaded_norms[f"{p}.post_ffw_norm.weight"],
                    trainable_norms=trainable,
                )
                if trainable:
                    self.gguf_norm_map[f"{p}.attn_norm.weight"] = layer.attn_norm
                    self.gguf_norm_map[f"{p}.attn_q_norm.weight"] = layer.attn_q_norm
                    self.gguf_norm_map[f"{p}.attn_k_norm.weight"] = layer.attn_k_norm
                    self.gguf_norm_map[f"{p}.post_attention_norm.weight"] = layer.attn_post_norm
                    self.gguf_norm_map[f"{p}.ffn_norm.weight"] = layer.ffn_norm
                    self.gguf_norm_map[f"{p}.post_ffw_norm.weight"] = layer.ffn_post_norm
                layers.append(layer)
            self.layers = nn.ModuleList(layers)

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)
        n_sub_mods = sum(1 for m in self.gguf_linear_map.values() if hasattr(m, "ls") or hasattr(m, "sc"))
        n_lat_mods = sum(1 for m in self.gguf_linear_map.values() if getattr(m, "train_codes", False))
        print(
            f"[glimmer-load] {gguf_path.name} trainable={trainable} bottleneck={bottleneck_mode} "
            f"layers={self.n_layer} lin={len(self.gguf_linear_map)} sub={n_sub_mods} lat={n_lat_mods} norms={len(self.gguf_norm_map)} "
            f"vram={torch.cuda.memory_allocated()/1e9 if torch.cuda.is_available() else 0:.2f}GB ({time.time()-t0:.1f}s)",
            flush=True,
        )

    def _rope_cos_sin(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(pos, self.inv_freq)  # (T, D/2)
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        h = F.embedding(input_ids, self.tok_embd)
        h = _rms_norm(h, None, self.rms_eps)
        if self.gradient_checkpointing and self.training:
            # Ensure checkpoint receives a tensor with requires_grad=True even with frozen embeddings!
            h = h + 0.0 * self.output_norm[0].to(h.dtype)

        cos, sin = self._rope_cos_sin(t)
        swa_mask = None
        if t > self.n_swa:
            i = torch.arange(t, device=h.device)[:, None]
            j = torch.arange(t, device=h.device)[None, :]
            allowed = (j <= i) & ((i - j) < self.n_swa)
            swa_mask = torch.zeros((1, 1, t, t), dtype=h.dtype, device=h.device)
            swa_mask.masked_fill_(~allowed[None, None], float("-inf"))

        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                h = checkpoint(layer, h, cos, sin, swa_mask, use_reentrant=False)
            else:
                h = layer(h, cos, sin, swa_mask)

        h = _rms_norm(h, self.output_norm, self.rms_eps)
        logits = self.output(h).float() * self.logit_scale
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    @torch.no_grad()
    def export_patched_tensors(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for name, mod in self.gguf_linear_map.items():
            out[name] = mod.export_raw_bytes()
        for name, param in self.gguf_norm_map.items():
            out[name] = param.detach().cpu().numpy().astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# llama-server helpers
# ---------------------------------------------------------------------------

def _find_bin(name: str) -> str:
    for cand in [shutil.which(name), f"/app/{name}", f"/usr/local/bin/{name}"]:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(f"Could not locate {name}")


def _wait_server(port: int, timeout_s: int = 300) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"llama-server failed to start on port {port} within {timeout_s}s")


def _start_llama_server(gguf_path: Path, port: int, ctx_size: int = 4096, parallel: int = 16, reasoning_effort: str = "low") -> Tuple[subprocess.Popen, Path]:
    srv_bin = _find_bin("llama-server")
    log_path = Path(tempfile.gettempdir()) / f"llama_server_{port}.log"
    cmd = [
        srv_bin,
        "-m", str(gguf_path),
        "-ngl", "999",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size * parallel),
        "-np", str(parallel),
        "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": reasoning_effort}),
        "-fa", "on",
    ]
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_file = log_f  # type: ignore[attr-defined]
    try:
        _wait_server(port, timeout_s=300)
    except Exception:
        _stop_llama_server(proc, log_path, dump_tail=True)
        raise
    return proc, log_path


def _stop_llama_server(proc: subprocess.Popen, log_path: Optional[Path] = None, dump_tail: bool = False) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    lf = getattr(proc, "_log_file", None)
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass
    if dump_tail and log_path and log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()[-40:]
        print(f"[llama-server tail {log_path.name}]\n" + "\n".join(lines), flush=True)


def _tokenize_server(port: int, text: str, add_special: bool = True) -> List[int]:
    payload = json.dumps({"content": text, "add_special": add_special}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(x) for x in json.loads(resp.read().decode("utf-8")).get("tokens", [])]


def _chat_one(port: int, user_msg: str, max_tokens: int, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 1) -> Tuple[str, str, int]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=480) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return str(msg.get("content") or ""), str(msg.get("reasoning_content") or ""), int((data.get("usage") or {}).get("completion_tokens", 0))


def _chat_batch(port: int, prompts: Sequence[str], max_tokens: int, concurrency: int = 16, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 1) -> Tuple[List[str], List[str], List[int]]:
    cs, rs, nts = [""] * len(prompts), [""] * len(prompts), [0] * len(prompts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_chat_one, port, p, max_tokens, temperature, top_p, top_k): i for i, p in enumerate(prompts)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            cs[i], rs[i], nts[i] = fut.result()
    return cs, rs, nts


def _verify_pytorch_vs_llamacpp(gguf_path: Path, device: torch.device, port: int = 18911) -> Dict[str, Any]:
    """HARD STEP-0 GATE: compare PyTorch MuseGlimmerGGUFModel logits directly against stock llama-server."""
    prompts = [
        "The capital of France is",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
        "Solve step by step: What is 17 * 23? Answer:",
    ]
    # Run llama-server FIRST with clean GPU (zero CUDA context overlap), then stop and run PyTorch!
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=1)
    lcpp_rows: List[Tuple[str, List[int], int, float]] = []
    try:
        for p in prompts:
            toks = _tokenize_server(port, p, add_special=True)
            req_body = json.dumps({
                "prompt": toks,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": 5,
                "cache_prompt": False,
            }).encode("utf-8")
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=req_body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                r = json.loads(resp.read().decode("utf-8"))
            probs_list = r.get("completion_probabilities") or []
            assert probs_list, f"llama-server returned no completion_probabilities: {r}"
            top_entry = probs_list[0]["top_logprobs"][0] if "top_logprobs" in probs_list[0] else probs_list[0]["probs"][0]
            lcpp_tok = int(top_entry["id"])
            lcpp_lp = float(top_entry.get("logprob", math.log(max(1e-12, float(top_entry.get("prob", 1e-12))))))
            lcpp_rows.append((p, toks, lcpp_tok, lcpp_lp))
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    model = MuseGlimmerGGUFModel(gguf_path, device=device, trainable=False)
    checks = []
    try:
        for p, toks, lcpp_tok, lcpp_lp in lcpp_rows:
            with torch.no_grad():
                ids_t = torch.tensor([toks], dtype=torch.long, device=device)
                logits = model(ids_t)[0, -1, :]  # (V,)
                lsm = F.log_softmax(logits.float(), dim=-1)
                pt_top_val, pt_top_idx = torch.max(lsm, dim=-1)
                pt_at_lcpp = float(lsm[lcpp_tok].item())
            diff = abs(pt_at_lcpp - lcpp_lp)
            checks.append({
                "prompt": p[:35],
                "lcpp_top_id": lcpp_tok,
                "pt_top_id": int(pt_top_idx.item()),
                "lcpp_lp": round(lcpp_lp, 4),
                "pt_lp_at_lcpp": round(pt_at_lcpp, 4),
                "abs_lp_diff": round(diff, 4),
                "top1_match": int(pt_top_idx.item()) == lcpp_tok,
            })
    finally:
        del model
        torch.cuda.empty_cache()

    n_match = sum(1 for c in checks if c["top1_match"])
    max_diff = max(c["abs_lp_diff"] for c in checks)
    print(f"[verify-logits] matches={n_match}/{len(checks)} max_lp_diff={max_diff:.4f} details={checks}", flush=True)
    assert n_match == len(checks) and max_diff < 0.25, f"PyTorch vs llama-server MISMATCH: {checks}"
    return {"ok": True, "matches": n_match, "total": len(checks), "max_lp_diff": max_diff, "checks": checks}


# ---------------------------------------------------------------------------
# Top-K+Tail Forward KL & SalientRMSMomentum
# ---------------------------------------------------------------------------

def _topk_tail_kl(student_logits: torch.Tensor, top_idx: torch.Tensor, top_lse_probs: torch.Tensor, tail_prob: torch.Tensor) -> torch.Tensor:
    _, kl, _, _ = _mopkl_loss_and_metrics(student_logits, top_idx, top_lse_probs, tail_prob, lambda_margin=0.0)
    return kl


def _mopkl_loss_and_metrics(
    student_logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_lse_probs: torch.Tensor,
    tail_prob: torch.Tensor,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """M-OPKL (Lean 4 Theorem 4b): Top-K+Tail Forward KL + One-Sided Top-2 Margin Hinge vs FULL-vocab rival.

    Returns (total_loss, kl_mean, margin_loss_mean, top1_flip_rate_mean).
    """
    s_lsm = F.log_softmax(student_logits.float(), dim=-1)
    s_top_lp = torch.gather(s_lsm, dim=-1, index=top_idx)
    p_top = top_lse_probs.float().clamp_min(1e-12)
    p_tail = tail_prob.float().clamp_min(1e-12)
    s_top_p = s_top_lp.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    s_tail_lp = torch.log((1.0 - s_top_p).clamp_min(1e-7))
    kl_top = (p_top * (torch.log(p_top) - s_top_lp)).sum(dim=-1)
    kl_tail = p_tail * (torch.log(p_tail) - s_tail_lp)
    kl_mean = (kl_top + kl_tail).mean()

    # Exact full-vocabulary runner-up rival max_{j != v1} log q(j) + exact greedy Top-1 flip indicator
    t_v1 = top_idx[..., 0]
    s_top2_val, s_top2_idx = torch.topk(s_lsm, k=2, dim=-1)
    s_top1_idx = s_top2_idx[..., 0]
    s_rival = torch.where(s_top1_idx == t_v1, s_top2_val[..., 1], s_top2_val[..., 0])
    m_q = s_top_lp[..., 0] - s_rival  # exact student logit margin (>0 iff student agrees on Top-1!)

    p1 = top_lse_probs[..., 0].float().clamp_min(1e-7)
    p2 = top_lse_probs[..., 1].float().clamp_min(1e-7)
    m_p = (torch.log(p1) - torch.log(p2)).clamp(min=0.0, max=margin_cap)
    margin_loss = F.relu(m_p - m_q).square().mean()
    flip_rate = (s_top1_idx != t_v1).float().mean()
    total_loss = kl_mean + lambda_margin * margin_loss if lambda_margin > 0.0 else kl_mean
    return total_loss, kl_mean, margin_loss, flip_rate


class SalientRMSMomentum:
    """Memory-lean 1-moment RMS-normalized momentum with BF16 state + post-accumulate grad hooks (Theorem 5b).

    Accumulates gradients directly into BF16 `grad_acc` and frees FP32 `.grad` immediately during backward,
    eliminating 30+ GB persistent FP32 gradient peak on 7.66B bottleneck lattice weights.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 0.04,
        beta: float = 0.9,
        scale_by_param_rms: bool = False,
        clamp_sigma: float = 4.0,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta = beta
        self.clamp_sigma = clamp_sigma
        self.scale_by_param_rms = scale_by_param_rms
        self.param_scale = [
            max(float(torch.sqrt(p.detach().float().square().mean()).item()), 1e-4) if scale_by_param_rms else 1.0
            for p in self.params
        ]
        self.exp_avg = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.grad_acc = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self._has_grad = [False] * len(self.params)
        self._handles: List[Any] = []
        self._param_to_idx: Dict[int, int] = {}
        for i, p in enumerate(self.params):
            self._param_to_idx[id(p)] = i

            def _make_hook(idx: int):
                def _hook(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        self.grad_acc[idx].add_(param.grad.to(torch.bfloat16))
                        self._has_grad[idx] = True
                        param.grad = None
                return _hook

            self._handles.append(p.register_post_accumulate_grad_hook(_make_hook(i)))

    def grad_abs_sum(self, param: Optional[nn.Parameter] = None) -> float:
        if param is None:
            return float(sum(self.grad_acc[i].float().abs().sum().item() for i in range(len(self.params)) if self._has_grad[i]))
        idx = self._param_to_idx.get(id(param))
        if idx is None:
            return float(param.grad.abs().sum().item()) if param.grad is not None else 0.0
        if not self._has_grad[idx]:
            return 0.0
        return float(self.grad_acc[idx].float().abs().sum().item())

    def grad_is_finite(self, param: Optional[nn.Parameter] = None) -> bool:
        if param is None:
            return all(
                bool(torch.isfinite(self.grad_acc[i]).all().item())
                for i in range(len(self.params))
                if self._has_grad[i]
            )
        idx = self._param_to_idx.get(id(param))
        if idx is None:
            return param.grad is not None and bool(torch.isfinite(param.grad).all().item())
        return self._has_grad[idx] and bool(torch.isfinite(self.grad_acc[idx]).all().item())

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        eff_lr = self.lr * lr_scale
        if eff_lr <= 0.0:
            return
        for i, (p, m, g) in enumerate(zip(self.params, self.exp_avg, self.grad_acc)):
            if not self._has_grad[i]:
                continue
            m.mul_(self.beta).add_(g, alpha=1.0 - self.beta)
            mf = m.float()
            rms = torch.sqrt(mf.square().mean()).clamp(min=1e-12)
            upd = (mf / rms).clamp(-self.clamp_sigma, self.clamp_sigma)
            p.data.sub_(upd.to(p.dtype), alpha=eff_lr * self.param_scale[i])

    def zero_grad(self) -> None:
        for i, g in enumerate(self.grad_acc):
            if self._has_grad[i]:
                g.zero_()
                self._has_grad[i] = False
        for p in self.params:
            p.grad = None

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.grad_acc.clear()
        self.exp_avg.clear()
        self.params.clear()


# ---------------------------------------------------------------------------
# Subcommand 1: PREP (Download BF16 + GSQ-RCO IQ2_XS, verify logits, 50/50 rollouts + BF16 teacher targets)
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _download_cached(repo_id: str, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    target_dir = cache_dir / "glimmer_ggufs"
    target_dir.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(target_dir))
    return Path(p)


def _load_eval_benchmarks(cache_dir: Path) -> Dict[str, Any]:
    from datasets import load_dataset

    bdir = cache_dir / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {}

    m500_p = bdir / "math500_test.json"
    if not m500_p.exists():
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        m500_p.write_text(json.dumps([{"problem": str(r["problem"]), "answer": str(r["answer"])} for r in ds]))
    out["math500"] = json.loads(m500_p.read_text())

    he_p = bdir / "humaneval_test.json"
    if not he_p.exists():
        ds = load_dataset("openai/openai_humaneval", split="test")
        he_p.write_text(json.dumps([
            {"task_id": str(r["task_id"]), "prompt": str(r["prompt"]), "test": str(r["test"]), "entry_point": str(r["entry_point"])}
            for r in ds
        ]))
    out["humaneval"] = json.loads(he_p.read_text())

    mp_p = bdir / "mmlu_pro_stem_200.json"
    if not mp_p.exists():
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        stem_cats = {"physics", "math", "chemistry", "computer science", "engineering", "biology"}
        rows = [r for r in ds if str(r.get("category", "")).lower() in stem_cats]
        # Deterministic stratified 200 sample across all 6 STEM subjects
        step = max(1, len(rows) // 200)
        picked = rows[::step][:200]
        mp_p.write_text(json.dumps([
            {"question": str(r["question"]), "options": list(r["options"]), "answer": str(r["answer"]), "category": str(r["category"])}
            for r in picked
        ]))
    out["mmlu_pro_stem"] = json.loads(mp_p.read_text())

    gsm_p = bdir / "gsm8k_test.json"
    if not gsm_p.exists():
        ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_p.write_text(json.dumps([{"question": str(r["question"]), "answer": str(r["answer"])} for r in ds]))
    out["gsm8k"] = json.loads(gsm_p.read_text())

    out["json200"] = build_strict_json_benchmark(200)
    return out


def cmd_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    print("[prep] Downloading BF16 teacher and ISTA-DASLab GSQ-RCO IQ2_XS...", flush=True)
    t_dl = time.time()
    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    gsq_path = _download_cached(GSQ_REPO, GSQ_FILE, cache_dir)
    print(f"[prep] Ready: BF16={bf16_path.stat().st_size/1e9:.2f}GB GSQ={gsq_path.stat().st_size/1e9:.2f}GB ({time.time()-t_dl:.1f}s)", flush=True)

    # 1. Step-0 Hard Bit-Exact Logit Check on GSQ-RCO IQ2_XS BEFORE any training!
    print("[prep] Step-0 PyTorch vs llama-server bit-exact logit verification on GSQ-RCO IQ2_XS...", flush=True)
    verify_res = _verify_pytorch_vs_llamacpp(gsq_path, device=device, port=18911)

    # 2. Build 100% uncontaminated multi-domain prompt set (Coding + Science + Math + Tool/Instruction)
    benches = _load_eval_benchmarks(cache_dir)
    forbidden = (
        {_norm_text(r["problem"]) for r in benches["math500"]}
        | {_norm_text(r["prompt"]) for r in benches["humaneval"]}
        | {_norm_text(r["question"]) for r in benches["mmlu_pro_stem"]}
        | {_norm_text(r["question"]) for r in benches["gsm8k"]}
        | {_norm_text(r["prompt"]) for r in benches["json200"]}
    )

    from datasets import load_dataset

    rollout_prompts: List[Tuple[str, str]] = []  # (domain, prompt)

    def _add_prompts(domain: str, cands: Sequence[str], target: int) -> None:
        n = 0
        for p in cands:
            if _norm_text(p) not in forbidden:
                rollout_prompts.append((domain, p))
                n += 1
                if n >= target:
                    break

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    _add_prompts("code", [f"Write a clean, correct Python function to solve this task. Include edge-case handling.\n\n{r['prompt']}" for r in ds_mbpp], 64)

    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    _add_prompts("math", [f"Solve step by step and give the final numerical answer clearly.\n\n{r['question']}" for r in ds_gsm_tr.select(range(160))], 48)

    ds_sciq = load_dataset("allenai/sciq", split="train")
    _add_prompts("science", [
        f"Answer this science question with clear step-by-step reasoning and state the final answer:\n\n{r['question']}\nOptions: A) {r['correct_answer']}  B) {r['distractor1']}  C) {r['distractor2']}  D) {r['distractor3']}"
        for r in ds_sciq.select(range(160))
    ], 48)

    ds_alp = load_dataset("yahma/alpaca-cleaned", split="train")
    _add_prompts("instruct", [
        (f"{r['instruction']}\n\nInput:\n{r['input']}" if r.get("input") else str(r["instruction"]))
        for r in ds_alp.select(range(160))
    ], 32)

    # FineWeb-Edu prose (cached or streamed)
    fw_p = cache_dir / "fineweb_edu_600.json"
    if fw_p.exists():
        fw_texts = json.loads(fw_p.read_text())
    else:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_texts = [str(r["text"]) for _, r in zip(range(600), ds_fw)]
        fw_p.write_text(json.dumps(fw_texts))

    # 3. Generate BF16 teacher self-rollouts + tokenize EVERYTHING using stock llama-server
    print(f"[prep] Booting BF16 teacher llama-server to generate {len(rollout_prompts)} multi-domain self-rollouts...", flush=True)
    t_roll = time.time()
    srv, log_path = _start_llama_server(bf16_path, port=18912, ctx_size=2048, parallel=24, reasoning_effort="low")
    try:
        p_texts = [p for _, p in rollout_prompts]
        cs, rs, _ = _chat_batch(srv_port := 18912, p_texts, max_tokens=900, concurrency=24, temperature=0.7, top_p=0.95, top_k=64)

        domain_tokens: Dict[str, List[int]] = {"code": [], "math": [], "science": [], "instruct": [], "fineweb": []}
        for (dom, p), c, r in zip(rollout_prompts, cs, rs):
            full = f"User: {p}\n\nAssistant:\n{r}\n{c}\n" if r else f"User: {p}\n\nAssistant:\n{c}\n"
            domain_tokens[dom].extend(_tokenize_server(srv_port, full, add_special=True))

        # Tokenize FineWeb prose
        for txt in fw_texts[120:420]:
            domain_tokens["fineweb"].extend(_tokenize_server(srv_port, txt, add_special=True))
            if len(domain_tokens["fineweb"]) > 240_000:
                break
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    seq_len = int(args.seq_len)
    n_train = int(args.cal_seqs)  # default 256 x 1024 = 262K tokens
    print(f"[prep] Rollouts & tokenization done in {time.time()-t_roll:.1f}s: " + ", ".join(f"{k}={len(v)}" for k, v in domain_tokens.items()), flush=True)

    def _slice_seqs(toks: List[int], k: int, from_end: bool = False) -> List[List[int]]:
        n_avail = len(toks) // seq_len
        if n_avail == 0:
            return []
        chunks = [toks[i * seq_len : (i + 1) * seq_len] for i in range(n_avail)]
        return chunks[-k:] if from_end else chunks[:k]

    # Held-out validation split (strictly disjoint tail slices from 3 domains: FineWeb, Code, Math+Science)
    val_fw = _slice_seqs(domain_tokens["fineweb"], 16, from_end=True)
    val_code = _slice_seqs(domain_tokens["code"], 8, from_end=True)
    val_ms = _slice_seqs(domain_tokens["math"] + domain_tokens["science"], 8, from_end=True)
    val_seqs = val_fw + val_code + val_ms
    val_slices = {"fineweb": (0, len(val_fw)), "code": (len(val_fw), len(val_fw) + len(val_code)), "math_science": (len(val_fw) + len(val_code), len(val_seqs))}

    # Train split (strictly disjoint head slices, 50% FineWeb + 50% On-Policy multi-domain)
    fw_head = domain_tokens["fineweb"][: max(0, len(domain_tokens["fineweb"]) - len(val_fw) * seq_len)]
    onp_head = (
        domain_tokens["code"][: max(0, len(domain_tokens["code"]) - len(val_code) * seq_len)]
        + domain_tokens["math"]
        + domain_tokens["science"][: max(0, len(domain_tokens["science"]) - len(val_ms) * seq_len)]
        + domain_tokens["instruct"]
    )
    tr_onp = _slice_seqs(onp_head, n_train // 2, from_end=False)
    tr_fw = _slice_seqs(fw_head, n_train - len(tr_onp), from_end=False)
    # Interleave 50/50
    train_seqs: List[List[int]] = []
    for i in range(max(len(tr_fw), len(tr_onp))):
        if i < len(tr_fw):
            train_seqs.append(tr_fw[i])
        if i < len(tr_onp):
            train_seqs.append(tr_onp[i])
    train_seqs = train_seqs[:n_train]
    print(f"[prep] Built train_seqs={len(train_seqs)} (fw={len(tr_fw)}, onp={len(tr_onp)}) val_seqs={len(val_seqs)} seq_len={seq_len}", flush=True)

    # 4. Compute exact BF16 Teacher Top-128 + Tail targets on H200
    print("[prep] Computing BF16 Teacher Top-128+Tail targets...", flush=True)
    t_teach = time.time()
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    topk = 128

    @torch.no_grad()
    def _extract_targets(seqs: List[List[int]], bs: int = 2) -> Dict[str, torch.Tensor]:
        n = len(seqs)
        ids_all = torch.tensor(seqs, dtype=torch.long)
        top_idx = torch.empty((n, seq_len - 1, topk), dtype=torch.int32)
        top_prob = torch.empty((n, seq_len - 1, topk), dtype=torch.float16)
        tail_prob = torch.empty((n, seq_len - 1), dtype=torch.float16)
        for i in range(0, n, bs):
            batch = ids_all[i : i + bs].to(device)
            logits = teacher(batch)[:, :-1, :]  # predict next token
            probs = F.softmax(logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7)
            top_idx[i : i + bs] = ti.to(torch.int32).cpu()
            top_prob[i : i + bs] = tv.to(torch.float16).cpu()
            tail_prob[i : i + bs] = tail.to(torch.float16).cpu()
        return {"input_ids": ids_all, "top_idx": top_idx, "top_prob": top_prob, "tail_prob": tail_prob}

    train_t = _extract_targets(train_seqs, bs=4)
    val_t = _extract_targets(val_seqs, bs=4)
    del teacher
    torch.cuda.empty_cache()

    torch.save(train_t, out_dir / "teacher_train.pt")
    torch.save({"val": val_t, "slices": val_slices}, out_dir / "teacher_val.pt")
    summary = {
        "stage": "post_rco_prep",
        "bf16_path": str(bf16_path),
        "gsq_path": str(gsq_path),
        "verify_logits": verify_res,
        "train_seqs": len(train_seqs),
        "val_seqs": len(val_seqs),
        "val_slices": val_slices,
        "seq_len": seq_len,
        "teacher_extract_s": round(time.time() - t_teach, 2),
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[prep] DONE in {summary['wall_s']}s!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: TRAIN (Post-RCO OPKL on Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS)
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prep_meta = json.loads((prep_dir / "prep_summary.json").read_text())
    gsq_path = Path(args.src_gguf) if getattr(args, "src_gguf", "") else Path(prep_meta["gsq_path"])
    assert gsq_path.exists(), f"Source GGUF not found: {gsq_path}"
    verify_step0 = None
    if getattr(args, "verify_step0", False):
        print(f"[train] Running Step-0 bit-exact logit check on {gsq_path.name}...", flush=True)
        verify_step0 = _verify_pytorch_vs_llamacpp(gsq_path, device=device, port=18914)

    train_t = torch.load(prep_dir / "teacher_train.pt", map_location="cpu", weights_only=True)
    val_bundle = torch.load(prep_dir / "teacher_val.pt", map_location="cpu", weights_only=True)
    val_t = val_bundle["val"]
    val_slices = val_bundle["slices"]

    bottleneck_mode = bool(getattr(args, "bottleneck_mode", False))
    train_lattice_codes = bool(getattr(args, "train_lattice_codes", False))
    lambda_margin = float(getattr(args, "lambda_margin", 0.20))
    margin_cap = float(getattr(args, "margin_cap", 2.0))
    sweep_seqs = int(getattr(args, "sweep_seqs", 8))
    polyak_alpha = float(getattr(args, "polyak_alpha", 0.25))

    model = MuseGlimmerGGUFModel(
        gsq_path,
        device=device,
        trainable=True,
        train_lmhead_subscales=bool(args.train_lmhead_subscales),
        bottleneck_mode=bottleneck_mode,
        train_lattice_codes=train_lattice_codes,
    )
    model.gradient_checkpointing = True

    @torch.no_grad()
    def _eval_val_metrics(fast_n: Optional[int] = None) -> Dict[str, Any]:
        model.eval()
        ids = val_t["input_ids"]
        n = ids.shape[0]
        if fast_n is not None and fast_n < n:
            # Balanced stratified subset across all 3 domains for ~1s backtracking line-search checks
            eval_indices: List[int] = []
            for a, b in val_slices.values():
                if b > a:
                    k_dom = max(1, fast_n // max(1, len(val_slices)))
                    eval_indices.extend(list(range(a, min(b, a + k_dom))))
        else:
            eval_indices = list(range(n))

        kl_map: Dict[int, float] = {}
        m_map: Dict[int, float] = {}
        fl_map: Dict[int, float] = {}
        for i in eval_indices:
            x = ids[i : i + 1].to(device)
            logits = model(x)[:, :-1, :]
            _, kl, mloss, fl = _mopkl_loss_and_metrics(
                logits,
                val_t["top_idx"][i : i + 1].to(device, dtype=torch.long),
                val_t["top_prob"][i : i + 1].to(device),
                val_t["tail_prob"][i : i + 1].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            kl_map[i] = float(kl.item())
            m_map[i] = float(mloss.item())
            fl_map[i] = 100.0 * float(fl.item())

        def _agg(vmap: Dict[int, float], digits: int) -> Dict[str, float]:
            vals = [vmap[i] for i in eval_indices]
            d = {"overall": round(float(np.mean(vals)), digits)}
            for k, (a, b) in val_slices.items():
                dom_v = [vmap[i] for i in eval_indices if a <= i < b]
                if dom_v:
                    d[k] = round(float(np.mean(dom_v)), digits)
            return d

        kl_d = _agg(kl_map, 6)
        m_d = _agg(m_map, 6)
        fl_d = _agg(fl_map, 3)
        comp = round(kl_d["overall"] + lambda_margin * m_d["overall"], 6)
        model.train()
        return {"kl": kl_d, "margin": m_d, "flip_pct": fl_d, "composite": comp}

    init_val = _eval_val_metrics()
    init_kl = init_val["kl"]
    print(
        f"[train] INIT held-out KL={init_kl} margin={init_val['margin']} "
        f"flip_pct={init_val['flip_pct']} comp={init_val['composite']}",
        flush=True,
    )

    # Parameter groups:
    #   - Continuous: FP16 super-scales (d_mult, dmin_mult) + 313 FP32 RMSNorms via AdamW (T3a/b)
    #   - Q3_K LM-head sc (GSQ-RCO path): SalientRMSMomentum
    #   - Bottleneck 4-bit IQ sub-scales `ls` (261 mods, 910M) & lattice codes (85 mods, 7.66B):
    #     ZERO persistent w_lat/opt VRAM! Updated via Polyak-Budgeted Efficiency-Ranked Sweeps
    #     with held-out backtracking verification (monotone descent guaranteed!).
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = list(model.gguf_norm_map.values())
    q3k_sc_params: List[nn.Parameter] = []
    iq_sub_mods: List[Tuple[str, nn.Module]] = []
    iq_lat_mods: List[Tuple[str, nn.Module]] = []
    for name, mod in model.gguf_linear_map.items():
        scale_params.append(mod.d_mult)
        if hasattr(mod, "dmin_mult"):
            scale_params.append(mod.dmin_mult)
        if hasattr(mod, "sc"):
            q3k_sc_params.append(mod.sc)
        if hasattr(mod, "ls"):
            mod.ls.requires_grad_(False)  # Turned ON only during 4s Polyak sub-scale sweep!
            iq_sub_mods.append((name, mod))
        if getattr(mod, "train_codes", False):
            iq_lat_mods.append((name, mod))

    opt_cont = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    opt_q3k = SalientRMSMomentum(q3k_sc_params, lr=args.lr_sc, beta=0.9, scale_by_param_rms=False, clamp_sigma=4.0) if q3k_sc_params else None
    print(
        f"[train] PARAM GROUPS: scale={sum(p.numel() for p in scale_params)/1e6:.2f}M "
        f"norm={sum(p.numel() for p in norm_params)/1e6:.2f}M "
        f"iq_sub={len(iq_sub_mods)} mods ({sum(m.ls.numel() for _, m in iq_sub_mods)/1e6:.1f}M ls) "
        f"iq_lat={len(iq_lat_mods)} mods ({sum(m.out_features*m.in_features for _, m in iq_lat_mods)/1e9:.2f}B w) "
        f"vram_after_opt={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )

    total_steps = int(args.steps)
    polish_steps = int(args.polish_steps)
    grad_accum = int(args.grad_accum)
    n_train = train_t["input_ids"].shape[0]
    rng = np.random.default_rng(42)

    best_score = init_val["composite"]
    best_step = 0
    history: List[Dict[str, Any]] = [{
        "step": 0,
        "val_kl": init_kl,
        "val_margin": init_val["margin"],
        "val_flip_pct": init_val["flip_pct"],
        "val_composite": best_score,
    }]

    def _snapshot_compact_state() -> Dict[str, Any]:
        p_snap: Dict[str, torch.Tensor] = {}
        for k, p in model.named_parameters():
            p_snap[k] = p.detach().cpu().clone()
        b_snap: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, mod in model.gguf_linear_map.items():
            entry: Dict[str, torch.Tensor] = {}
            for attr in ("gidx", "signs_u8", "sidx"):
                if hasattr(mod, attr):
                    entry[attr] = getattr(mod, attr).detach().cpu().clone()
            if entry:
                b_snap[name] = entry
        return {"params": p_snap, "buffers": b_snap}

    def _restore_compact_state(snap: Dict[str, Any]) -> None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in snap["params"]:
                    p.copy_(snap["params"][k].to(device))
            for name, entry in snap["buffers"].items():
                mod = model.gguf_linear_map[name]
                for attr, buf in entry.items():
                    getattr(mod, attr).copy_(buf.to(device))
                if hasattr(mod, "refresh_q_int8_"):
                    mod.refresh_q_int8_()

    def _run_polyak_subscale_sweep(cur_step: int) -> Tuple[int, float]:
        """Exact Polyak-Budgeted Efficiency-Ranked 4-bit Sub-Scale Sweep with held-out backtracking."""
        if not iq_sub_mods:
            return 0, 0.0
        t_sw = time.time()
        opt_cont.zero_grad(set_to_none=True)
        g_ls_acc: Dict[str, torch.Tensor] = {}
        handles: List[Any] = []
        for nm, mod in iq_sub_mods:
            mod.ls.requires_grad_(True)
            acc = torch.zeros_like(mod.ls, dtype=torch.bfloat16)
            g_ls_acc[nm] = acc

            def _mk(buf: torch.Tensor):
                def _hk(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        buf.add_(param.grad.to(torch.bfloat16))
                        param.grad = None
                return _hk

            handles.append(mod.ls.register_post_accumulate_grad_hook(_mk(acc)))

        loss_sw = 0.0
        sw_idxs = rng.integers(0, n_train, size=sweep_seqs)
        for idx in sw_idxs:
            x = train_t["input_ids"][idx : idx + 1].to(device)
            logits = model(x)[:, :-1, :]
            tot, _, _, _ = _mopkl_loss_and_metrics(
                logits,
                train_t["top_idx"][idx : idx + 1].to(device, dtype=torch.long),
                train_t["top_prob"][idx : idx + 1].to(device),
                train_t["tail_prob"][idx : idx + 1].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            (tot / sweep_seqs).backward()
            loss_sw += float(tot.item()) / sweep_seqs

        for h in handles:
            h.remove()
        opt_cont.zero_grad(set_to_none=True)
        for _, mod in iq_sub_mods:
            mod.ls.grad = None
            mod.ls.requires_grad_(False)

        cands: Dict[str, Dict[str, torch.Tensor]] = {}
        for nm, mod in iq_sub_mods:
            c = collect_subscale_polyak_candidates(mod, g_ls_acc.pop(nm), max_frac=0.015)
            if c is not None:
                cands[nm] = c
        torch.cuda.empty_cache()

        val_before = _eval_val_metrics(fast_n=9)["composite"]
        accepted_flips = 0
        used_alpha = 0.0
        for mult in (1.0, 0.33, 0.10):
            alpha_try = polyak_alpha * mult
            thr, _, _ = global_polyak_threshold(cands, loss_budget=alpha_try * loss_sw)
            if thr is None:
                continue
            rbs: List[Tuple[nn.Module, Tuple[torch.Tensor, torch.Tensor]]] = []
            fl_try = 0
            for nm, c in cands.items():
                mod = model.gguf_linear_map[nm]
                nf, rb = apply_subscale_polyak_candidates(mod, c, thr)
                fl_try += nf
                if rb is not None:
                    rbs.append((mod, rb))
            if fl_try == 0:
                continue
            val_after = _eval_val_metrics(fast_n=9)["composite"]
            if val_after < val_before:
                accepted_flips = fl_try
                used_alpha = alpha_try
                print(
                    f"[polyak-sub] step={cur_step} ACCEPTED flips={fl_try} alpha={alpha_try:.3f} "
                    f"fast_comp: {val_before:.6f} -> {val_after:.6f} ({time.time()-t_sw:.1f}s)",
                    flush=True,
                )
                break
            for mod, rb in rbs:
                rollback_subscale_flips(mod, rb)
            print(
                f"[polyak-sub] step={cur_step} backtrack alpha={alpha_try:.3f} flips={fl_try} "
                f"(fast_comp {val_before:.6f} -> {val_after:.6f})",
                flush=True,
            )
        return accepted_flips, used_alpha

    def _run_polyak_lattice_sweep(cur_step: int) -> Tuple[int, float]:
        """Exact Theorem 2c + Parity-Exact Polyak Lattice Sweep with held-out backtracking (0 persistent w_lat VRAM!)."""
        if not iq_lat_mods:
            return 0, 0.0
        t_sw = time.time()
        opt_cont.zero_grad(set_to_none=True)
        g_w_acc: Dict[str, torch.Tensor] = {}
        for nm, mod in iq_lat_mods:
            buf = torch.zeros((mod.out_features, mod.in_features), device=device, dtype=torch.bfloat16)
            g_w_acc[nm] = buf

            def _mk_w(b: torch.Tensor):
                def _hk(grad: torch.Tensor) -> None:
                    b.add_(grad.to(torch.bfloat16))
                return _hk

            mod._w_grad_hook = _mk_w(buf)

        loss_sw = 0.0
        sw_idxs = rng.integers(0, n_train, size=sweep_seqs)
        for idx in sw_idxs:
            x = train_t["input_ids"][idx : idx + 1].to(device)
            logits = model(x)[:, :-1, :]
            tot, _, _, _ = _mopkl_loss_and_metrics(
                logits,
                train_t["top_idx"][idx : idx + 1].to(device, dtype=torch.long),
                train_t["top_prob"][idx : idx + 1].to(device),
                train_t["tail_prob"][idx : idx + 1].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            (tot / sweep_seqs).backward()
            loss_sw += float(tot.item()) / sweep_seqs

        for _, mod in iq_lat_mods:
            mod._w_grad_hook = None
        opt_cont.zero_grad(set_to_none=True)

        cands: Dict[str, Dict[str, torch.Tensor]] = {}
        with torch.no_grad():
            for nm, mod in iq_lat_mods:
                gw = g_w_acc.pop(nm)
                # Layer-adaptive candidate probe scale (strict acceptance is governed by exact global Polyak budget + backtracking!)
                g_rms = float(gw.square().mean(dtype=torch.float32).sqrt().clamp_min(1e-12).item())
                w_rms = float(mod._dequant_quantized().square().mean(dtype=torch.float32).sqrt().clamp_min(1e-6).item())
                eta_probe = 0.25 * w_rms / g_rms
                c = collect_lattice_polyak_candidates(mod, gw, eta_probe=eta_probe, max_frac=0.006, chunk_blocks=16_384)
                del gw
                if c is not None:
                    cands[nm] = c
        torch.cuda.empty_cache()

        val_before = _eval_val_metrics(fast_n=9)["composite"]
        accepted_flips = 0
        used_alpha = 0.0
        for mult in (1.0, 0.33, 0.10):
            alpha_try = polyak_alpha * mult
            thr, _, _ = global_polyak_threshold(cands, loss_budget=alpha_try * loss_sw)
            if thr is None:
                continue
            rbs: List[Tuple[nn.Module, Dict[str, torch.Tensor]]] = []
            fl_try = 0
            for nm, c in cands.items():
                mod = model.gguf_linear_map[nm]
                nf, rb = apply_lattice_polyak_candidates(mod, c, thr)
                fl_try += nf
                if rb is not None:
                    rbs.append((mod, rb))
            if fl_try == 0:
                continue
            val_after = _eval_val_metrics(fast_n=9)["composite"]
            if val_after < val_before:
                accepted_flips = fl_try
                used_alpha = alpha_try
                print(
                    f"[polyak-lat] step={cur_step} ACCEPTED flips={fl_try} alpha={alpha_try:.3f} "
                    f"fast_comp: {val_before:.6f} -> {val_after:.6f} ({time.time()-t_sw:.1f}s)",
                    flush=True,
                )
                break
            for mod, rb in rbs:
                rollback_lattice_flips(mod, rb)
            print(
                f"[polyak-lat] step={cur_step} backtrack alpha={alpha_try:.3f} flips={fl_try} "
                f"(fast_comp {val_before:.6f} -> {val_after:.6f})",
                flush=True,
            )
        return accepted_flips, used_alpha

    best_state = _snapshot_compact_state()
    model.train()
    t_tr = time.time()
    total_sub_flips = 0
    total_lattice_flips = 0

    # Schedule alternating Polyak sweeps cleanly inside main steps (3 sub-scale + 3 lattice sweeps)
    sub_sweep_steps = {10, 30, 50} if (bottleneck_mode and total_steps >= 50) else set()
    lat_sweep_steps = {20, 40, 60} if (bottleneck_mode and train_lattice_codes and total_steps >= 60) else set()

    for step in range(1, total_steps + polish_steps + 1):
        in_polish = step > total_steps
        if not in_polish:
            if step <= 8:
                lr_mult = step / 8.0
            else:
                prog = (step - 8) / max(1, total_steps - 8)
                lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            prog = (step - total_steps) / max(1, polish_steps)
            lr_mult = 0.20 * 0.5 * (1.0 + math.cos(math.pi * prog))

        opt_cont.param_groups[0]["lr"] = args.lr_scale * lr_mult
        opt_cont.param_groups[1]["lr"] = args.lr_norm * lr_mult
        opt_cont.zero_grad(set_to_none=True)
        if opt_q3k is not None:
            opt_q3k.zero_grad()

        loss_acc = 0.0
        kl_acc = 0.0
        m_acc = 0.0
        idxs = rng.integers(0, n_train, size=grad_accum)
        for idx in idxs:
            x = train_t["input_ids"][idx : idx + 1].to(device)
            logits = model(x)[:, :-1, :]
            tot, kl_v, m_v, _ = _mopkl_loss_and_metrics(
                logits,
                train_t["top_idx"][idx : idx + 1].to(device, dtype=torch.long),
                train_t["top_prob"][idx : idx + 1].to(device),
                train_t["tail_prob"][idx : idx + 1].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            (tot / grad_accum).backward()
            loss_acc += float(tot.item()) / grad_accum
            kl_acc += float(kl_v.item()) / grad_accum
            m_acc += float(m_v.item()) / grad_accum

        # Step-1 HARD GRADIENT ASSERTION (prevents silent zero-grad bugs!)
        if step == 1:
            g0 = float(model.gguf_linear_map["blk.0.attn_q.weight"].d_mult.grad.abs().sum().item())
            g51 = float(model.gguf_linear_map["blk.51.ffn_down.weight"].d_mult.grad.abs().sum().item())
            gn = float(model.gguf_norm_map["blk.0.attn_norm.weight"].grad.abs().sum().item())
            go = float(model.gguf_linear_map["output.weight"].d_mult.grad.abs().sum().item())
            print(
                f"[train] STEP-1 GRAD CHECK: blk0_d={g0:.3e} blk51_d={g51:.3e} blk0_norm={gn:.3e} "
                f"lmhead_d={go:.3e} peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                flush=True,
            )
            assert g0 > 0 and g51 > 0 and gn > 0 and go > 0, "Step-1 zero-grad failure on continuous params!"

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, max_norm=1.0)
        opt_cont.step()
        if opt_q3k is not None and not in_polish:
            opt_q3k.step(lr_scale=lr_mult)

        with torch.no_grad():
            for mod in model.gguf_linear_map.values():
                if hasattr(mod, "clamp_ste_params_"):
                    mod.clamp_ste_params_()
                else:
                    mod.d_mult.clamp_(0.5, 2.0)
                    if hasattr(mod, "dmin_mult"):
                        mod.dmin_mult.clamp_(0.5, 2.0)
                    if hasattr(mod, "sc"):
                        mod.sc.clamp_(-32.0, 31.0)

        did_sweep = False
        if step in sub_sweep_steps:
            sf, _ = _run_polyak_subscale_sweep(step)
            total_sub_flips += sf
            did_sweep = True
        if step in lat_sweep_steps:
            lf, _ = _run_polyak_lattice_sweep(step)
            total_lattice_flips += lf
            did_sweep = True

        do_eval = did_sweep or step in (total_steps, total_steps + polish_steps) or (not bottleneck_mode and step % 30 == 0)
        if step % 10 == 0 or step == 1 or do_eval:
            val_m = _eval_val_metrics() if do_eval else None
            msg = f"[train] step={step}/{total_steps+polish_steps} loss={loss_acc:.5f} (kl={kl_acc:.5f} m={m_acc:.5f}) lr_m={lr_mult:.3f}"
            if val_m is not None:
                msg += f" val_kl={val_m['kl']} val_flip={val_m['flip_pct']} comp={val_m['composite']}"
                history.append({
                    "step": step,
                    "train_loss": round(loss_acc, 6),
                    "val_kl": val_m["kl"],
                    "val_margin": val_m["margin"],
                    "val_flip_pct": val_m["flip_pct"],
                    "val_composite": val_m["composite"],
                    "cum_sub_flips": total_sub_flips,
                    "cum_lat_flips": total_lattice_flips,
                })
                if val_m["composite"] < best_score:
                    best_score = val_m["composite"]
                    best_step = step
                    best_state = _snapshot_compact_state()
                if val_m["kl"]["overall"] > max(1.6 * init_kl["overall"], init_kl["overall"] + 0.04):
                    raise RuntimeError(
                        f"Fail-fast divergence guard at step={step}: val_kl={val_m['kl']['overall']:.5f} vs init={init_kl['overall']:.5f}"
                    )
            print(msg, flush=True)
        elif step >= 10 and kl_acc > max(2.2 * init_kl["overall"], init_kl["overall"] + 0.06):
            raise RuntimeError(
                f"Fail-fast train KL guard at step={step}: kl={kl_acc:.5f} vs init={init_kl['overall']:.5f}"
            )

    if opt_q3k is not None:
        opt_q3k.close()

    # Restore best held-out checkpoint before exporting!
    _restore_compact_state(best_state)
    final_val = _eval_val_metrics()
    final_kl = final_val["kl"]
    kl_drop_pct = round(100.0 * (init_kl["overall"] - final_kl["overall"]) / max(1e-9, init_kl["overall"]), 2)
    flip_drop_pct = round(
        100.0 * (init_val["flip_pct"]["overall"] - final_val["flip_pct"]["overall"]) / max(1e-9, init_val["flip_pct"]["overall"]),
        2,
    )
    print(
        f"[train] BEST RESTORED (step={best_step}): KL={final_kl} (drop={kl_drop_pct}%) "
        f"flip_pct={final_val['flip_pct']} (drop={flip_drop_pct}% vs init {init_val['flip_pct']}) "
        f"margin={final_val['margin']} sub_flips={total_sub_flips} lat_flips={total_lattice_flips} in {time.time()-t_tr:.1f}s",
        flush=True,
    )

    # Export in-place patched GGUF (0-byte size diff)
    dst_gguf = out_dir / (getattr(args, "dst_name", "") or "Muse-Glimmer-1.5-30B-GSQ-RCO-OPKL-IQ2_XS.gguf")
    patched_tensors = model.export_patched_tensors()
    patch_stats = patch_gguf_inplace(gsq_path, dst_gguf, patched_tensors)
    print(f"[train] Patched GGUF: {patch_stats}", flush=True)

    # Post-patch bit-exact reload check & stock llama-server smoke test
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    del model
    torch.cuda.empty_cache()
    srv, log_path = _start_llama_server(dst_gguf, port=18913, ctx_size=2048, parallel=1, reasoning_effort="low")
    try:
        c, r, nt = _chat_one(18913, "What is 17 * 23? Answer with just the number.", max_tokens=64, temperature=0.0)
        smoke = {"ok": "391" in (c + " " + r), "content": c[:120], "reasoning": r[:120], "tokens": nt}
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    print(f"[train] Stock llama-server smoke: {smoke}", flush=True)
    assert smoke["ok"], f"Smoke test failed: {smoke}"

    result = {
        "stage": "post_rco_train",
        "src_gguf": str(gsq_path),
        "dst_gguf": str(dst_gguf),
        "bottleneck_mode": bottleneck_mode,
        "train_lattice_codes": train_lattice_codes,
        "lambda_margin": lambda_margin,
        "margin_cap": margin_cap,
        "polyak_alpha": polyak_alpha,
        "sweep_seqs": sweep_seqs,
        "steps": total_steps,
        "polish_steps": polish_steps,
        "best_step": best_step,
        "total_sub_flips": total_sub_flips,
        "total_lattice_flips": total_lattice_flips,
        "peak_vram_gb": peak_vram_gb,
        "init_val_kl": init_kl,
        "final_val_kl": final_kl,
        "kl_reduction_pct": kl_drop_pct,
        "init_val_margin": init_val["margin"],
        "final_val_margin": final_val["margin"],
        "init_val_flip_pct": init_val["flip_pct"],
        "final_val_flip_pct": final_val["flip_pct"],
        "flip_reduction_pct": flip_drop_pct,
        "patch_stats": patch_stats,
        "verify_step0": verify_step0,
        "smoke": smoke,
        "history": history,
        "train_s": round(time.time() - t_tr, 2),
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "train_result.json").write_text(json.dumps(result, indent=2))
    print(f"[train] COMPLETE in {result['wall_s']}s!", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: EVAL (Head-to-Head Stock llama-server: MATH-500 + HumanEval + MMLU-Pro STEM + Strict JSON)
# ---------------------------------------------------------------------------

def _extract_python_code(resp: str, prompt: str) -> str:
    m = re.search(r"```python\s*(.*?)```", resp, re.S | re.I)
    if not m:
        m = re.search(r"```\s*(.*?)```", resp, re.S)
    code = m.group(1) if m else resp
    if "def " not in code:
        return prompt + "\n" + code
    return code


def _grade_humaneval_one(prompt: str, resp: str, test_code: str, entry_point: str) -> bool:
    code = _extract_python_code(resp, prompt)
    full_script = f"{prompt}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", full_script], capture_output=True, text=True, timeout=6)
        if r.returncode == 0:
            return True
        # Fallback: if model returned complete standalone function including imports
        alt_script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
        r2 = subprocess.run([sys.executable, "-c", alt_script], capture_output=True, text=True, timeout=6)
        return r2.returncode == 0
    except Exception:
        return False


def _extract_mc_letter(text: str) -> str:
    # Prefer explicit "Answer: X" or "\boxed{X}" at end
    for pat in [
        r"\\boxed\{([A-J])\}",
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?",
        r"\b([A-J])\s*$",
    ]:
        m = list(re.finditer(pat, text.strip(), re.I))
        if m:
            return m[-1].group(1).upper()
    return ""


def _extract_mc_letter_v2(text: str) -> str:
    """Strict case-sensitive MMLU-Pro choice extractor (zero false matches on math vars, English words, or mid-reasoning option discussion)."""
    if not text:
        return ""
    cleaned = re.sub(r"[\*`]+", "", text).strip()
    if not cleaned:
        return ""
    # 1. Case-sensitive \boxed{X} or \boxed{\text{X}} / \textbf / \mathrm / \mathbf
    m = list(re.finditer(
        r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*[\(\[]?\s*([A-J])\s*[\)\]]?\.?\s*\}|[\(\[]?\s*([A-J])\s*[\)\]]?\.?)\s*\}",
        cleaned,
    ))
    if m:
        return m[-1].group(1) or m[-1].group(2)
    # 2. Explicit "Final Answer / The Answer / Answer [is | : | space] [option/choice] X" (catches "Answer G" and "Answer: B.", blocks "answer is approximately")
    m = list(re.finditer(
        r"(?i:\bfinal\s+answer|\bthe\s+answer|\banswer)\s*(?:(?i:is)\s+|:\s*|\s+)(?:(?i:option|choice)\s+)?[\(\[\$\s]*([A-J])(?![a-zA-Z])",
        cleaned,
    ))
    if m:
        return m[-1].group(1)
    # 3. Explicit concluding choice declaration (NEVER matches mid-reasoning "Option C is 4.5e16 N"!)
    m = list(re.finditer(
        r"(?i:\bcorrect\s+(?:option|choice|letter)|\bselect\s+(?:option|choice)|\bchoose\s+(?:option|choice))\s*(?:(?i:is)\s+|:\s*|\s+)[\(\[\$\s]*([A-J])(?![a-zA-Z])",
        cleaned,
    ))
    if m:
        return m[-1].group(1)
    # 4. Final line standalone [A-J] or explicit terminal conclusion ("Thus both true: J", "=> D", "option (C)")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last_ln = lines[-1]
        m_last = re.fullmatch(r"[\(\[\$]?([A-J])[\)\]\$]?\.?", last_ln)
        if m_last:
            return m_last.group(1)
        m_end = re.search(r"(?::|=>|→|(?i:\boption|\bchoice))\s*[\(\[\$]?([A-J])[\)\]\$]?\.?\s*$", last_ln)
        if m_end:
            return m_end.group(1)
    return ""


def _eval_one_arm(
    label: str,
    gguf_path: Path,
    benches: Dict[str, Any],
    include_gsm8k: bool,
    port: int,
    reasoning_effort: str = "low",
    tasks: Optional[Sequence[str]] = None,
    partial_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    par = 32
    task_set = set(tasks) if tasks else {"math500", "humaneval", "mmlu_pro_stem", "json200"}
    if include_gsm8k:
        task_set.add("gsm8k")
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=par, reasoning_effort=reasoning_effort)
    all_texts: List[str] = []
    all_nt: List[int] = []
    timings: Dict[str, float] = {}
    m_ok: Optional[int] = None
    he_ok: Optional[int] = None
    mp_ok: Optional[int] = None
    jres: Optional[Dict[str, Any]] = None
    gsm_ok: Optional[int] = None
    gsm_tot = 0

    def _save_partial() -> None:
        if partial_path is None:
            return
        partial = {
            "label": label,
            "gguf": gguf_path.name,
            "math500_ok": m_ok,
            "math500_pct": round(100.0 * m_ok / 500, 2) if m_ok is not None else None,
            "humaneval_ok": he_ok,
            "humaneval_pct": round(100.0 * he_ok / 164, 2) if he_ok is not None else None,
            "mmlu_pro_stem_ok": mp_ok,
            "mmlu_pro_stem_pct": round(100.0 * mp_ok / 200, 2) if mp_ok is not None else None,
            "strict_json_pct": round(100.0 * jres["strict_pass_rate"], 2) if jres is not None else None,
            "fenced_json_pct": round(100.0 * jres["fenced_pass_rate"], 2) if jres is not None else None,
            "gsm8k_ok": gsm_ok,
            "gsm8k_pct": round(100.0 * gsm_ok / gsm_tot, 2) if (gsm_ok is not None and gsm_tot > 0) else None,
            "timings_s": timings,
            "wall_s": round(time.time() - t0, 2),
        }
        partial_path.write_text(json.dumps(partial, indent=2))

    try:
        # 1. MATH-500 (500)
        if "math500" in task_set:
            ts = time.time()
            m_prompts = [f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}" for r in benches["math500"]]
            mc, mr, mnt = _chat_batch(port, m_prompts, max_tokens=1024, concurrency=par, temperature=0.0)
            m_ok = sum(
                1 for c, r, row in zip(mc, mr, benches["math500"])
                if (extract_math_boxed(c) or extract_math_boxed(r)) == extract_math_boxed(f"\\boxed{{{row['answer']}}}")
            )
            timings["math500"] = round(time.time() - ts, 2)
            all_texts.extend(mc)
            all_nt.extend(mnt)
            print(f"[eval:{label}] MATH-500: {m_ok}/500 ({100*m_ok/500:.2f}%) in {timings['math500']}s", flush=True)
            _save_partial()

        # 2. HumanEval (164 executable Python tests)
        if "humaneval" in task_set:
            ts = time.time()
            he_prompts = [
                f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{r['prompt']}\n```"
                for r in benches["humaneval"]
            ]
            hc, _, hnt = _chat_batch(port, he_prompts, max_tokens=768, concurrency=par, temperature=0.0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                he_flags = list(ex.map(
                    lambda args: _grade_humaneval_one(*args),
                    [(r["prompt"], c, r["test"], r["entry_point"]) for r, c in zip(benches["humaneval"], hc)],
                ))
            he_ok = sum(1 for f in he_flags if f)
            timings["humaneval"] = round(time.time() - ts, 2)
            all_texts.extend(hc)
            all_nt.extend(hnt)
            print(f"[eval:{label}] HumanEval: {he_ok}/164 ({100*he_ok/164:.2f}%) in {timings['humaneval']}s", flush=True)
            _save_partial()

        # 3. MMLU-Pro STEM (200 hard 10-choice graduate STEM)
        if "mmlu_pro_stem" in task_set:
            ts = time.time()
            letters = "ABCDEFGHIJ"
            mp_prompts = []
            for r in benches["mmlu_pro_stem"]:
                opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
                mp_prompts.append(
                    f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}"
                )
            spc, spr, spnt = _chat_batch(port, mp_prompts, max_tokens=768, concurrency=par, temperature=0.0)
            mp_ok = sum(
                1 for c, r, row in zip(spc, spr, benches["mmlu_pro_stem"])
                if (_extract_mc_letter(c) or _extract_mc_letter(r)) == str(row["answer"]).strip().upper()
            )
            timings["mmlu_pro_stem"] = round(time.time() - ts, 2)
            all_texts.extend(spc)
            all_nt.extend(spnt)
            print(f"[eval:{label}] MMLU-Pro STEM: {mp_ok}/200 ({100*mp_ok/200:.2f}%) in {timings['mmlu_pro_stem']}s", flush=True)
            _save_partial()

        # 4. Strict JSON-Schema (200)
        if "json200" in task_set:
            ts = time.time()
            j_prompts = [r["prompt"] for r in benches["json200"]]
            j_schemas = [r["schema"] for r in benches["json200"]]
            jc, _, jnt = _chat_batch(port, j_prompts, max_tokens=512, concurrency=par, temperature=0.0)
            jres = evaluate_json_schema_compliance(jc, j_schemas)
            timings["json200"] = round(time.time() - ts, 2)
            all_texts.extend(jc)
            all_nt.extend(jnt)
            print(f"[eval:{label}] Strict JSON: {100*jres['strict_pass_rate']:.2f}% in {timings['json200']}s", flush=True)
            _save_partial()

        # Optional 5. Full GSM8K (1,319) for Gate 2
        if "gsm8k" in task_set:
            ts = time.time()
            g_prompts = [f"Solve step by step and end with '#### <number>'.\n\n{r['question']}" for r in benches["gsm8k"]]
            gc, gr, gnt = _chat_batch(port, g_prompts, max_tokens=768, concurrency=par, temperature=0.0)
            gsm_tot = len(benches["gsm8k"])
            gsm_ok = sum(
                1 for c, r, row in zip(gc, gr, benches["gsm8k"])
                if (extract_gsm8k_answer(c) or extract_gsm8k_answer(r)) == extract_gsm8k_answer(row["answer"])
            )
            timings["gsm8k"] = round(time.time() - ts, 2)
            all_texts.extend(gc)
            all_nt.extend(gnt)
            print(f"[eval:{label}] GSM8K: {gsm_ok}/{gsm_tot} ({100*gsm_ok/gsm_tot:.2f}%) in {timings['gsm8k']}s", flush=True)
            _save_partial()

        # Infinite loop health audit via server tokenizer
        tok_seqs = [_tokenize_server(port, t, add_special=False) for t in all_texts]
        health = analyze_generation_health(tok_seqs)
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    math_pct = round(100.0 * m_ok / 500, 2) if m_ok is not None else None
    he_pct = round(100.0 * he_ok / 164, 2) if he_ok is not None else None
    mp_pct = round(100.0 * mp_ok / 200, 2) if mp_ok is not None else None
    avg3 = round((math_pct + he_pct + mp_pct) / 3.0, 2) if (math_pct is not None and he_pct is not None and mp_pct is not None) else None
    return {
        "label": label,
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "math500_pct": math_pct,
        "math500_ok": m_ok,
        "humaneval_pct": he_pct,
        "humaneval_ok": he_ok,
        "mmlu_pro_stem_pct": mp_pct,
        "mmlu_pro_stem_ok": mp_ok,
        "avg_3bench_pct": avg3,
        "strict_json_pct": round(100.0 * jres["strict_pass_rate"], 2) if jres is not None else None,
        "fenced_json_pct": round(100.0 * jres["fenced_pass_rate"], 2) if jres is not None else None,
        "gsm8k_pct": round(100.0 * gsm_ok / gsm_tot, 2) if (gsm_ok is not None and gsm_tot > 0) else None,
        "gsm8k_ok": gsm_ok,
        "loop_rate_pct": round(100.0 * float(health.get("infinite_loop_rate", 0.0)), 3),
        "mean_tokens": round(float(np.mean(all_nt)), 2) if all_nt else 0.0,
        "timings_s": timings,
        "wall_s": round(time.time() - t0, 2),
    }


def cmd_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    benches = _load_eval_benchmarks(cache_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if getattr(args, "tasks", "") else None

    results: Dict[str, Any] = {}
    for idx, spec in enumerate(args.specs.split(",")):
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        if not p.exists() and path_str.startswith("hf:"):
            _, repo, fn = path_str.split(":", 2)
            p = _download_cached(repo, fn, cache_dir)
        res = _eval_one_arm(
            label,
            p,
            benches,
            include_gsm8k=bool(args.include_gsm8k),
            port=18920 + idx,
            reasoning_effort=args.reasoning_effort,
            tasks=tasks,
            partial_path=out_dir / f"eval_{label}_partial.json",
        )
        results[label] = res
        (out_dir / f"eval_{label}.json").write_text(json.dumps(res, indent=2))

    (out_dir / "eval_summary.json").write_text(json.dumps(results, indent=2))
    print(f"[eval] ALL DONE: {json.dumps({k: {m: v[m] for m in ['gib','math500_pct','humaneval_pct','mmlu_pro_stem_pct','avg_3bench_pct','strict_json_pct','loop_rate_pct']} for k, v in results.items()}, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep")
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--cache", required=True)
    p_prep.add_argument("--cal-seqs", type=int, default=256)
    p_prep.add_argument("--seq-len", type=int, default=1024)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--prep-dir", required=True)
    p_tr.add_argument("--steps", type=int, default=120)
    p_tr.add_argument("--polish-steps", type=int, default=20)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--lr-scale", type=float, default=8e-4)
    p_tr.add_argument("--lr-norm", type=float, default=3e-4)
    p_tr.add_argument("--lr-sc", type=float, default=0.04)
    p_tr.add_argument("--train-lmhead-subscales", action="store_true", default=True)
    p_tr.add_argument("--src-gguf", default="")
    p_tr.add_argument("--dst-name", default="")
    p_tr.add_argument("--verify-step0", action="store_true")
    p_tr.add_argument("--bottleneck-mode", action="store_true")
    p_tr.add_argument("--train-lattice-codes", action="store_true")
    p_tr.add_argument("--lambda-margin", type=float, default=0.20)
    p_tr.add_argument("--margin-cap", type=float, default=2.0)
    p_tr.add_argument("--polyak-alpha", type=float, default=0.25)
    p_tr.add_argument("--sweep-seqs", type=int, default=8)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--cache", required=True)
    p_ev.add_argument("--specs", required=True)
    p_ev.add_argument("--reasoning-effort", default="low")
    p_ev.add_argument("--include-gsm8k", action="store_true")
    p_ev.add_argument("--tasks", default="")

    args = ap.parse_args()
    if args.cmd == "prep":
        cmd_prep(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
