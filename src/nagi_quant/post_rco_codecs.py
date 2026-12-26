"""Universal bit-exact differentiable GGML super-block scale & codec engine for Post-RCO GGUF-OPKL.

Covers ALL 11 quantized GGML formats used in ISTA-DASLab GSQ-RCO mixed-precision GGUFs
by integer GGML type ID (works even when PyPI `gguf` predates Q2_0=42!):
  Homogeneous FP16 super-scale d (Theorem 4a):
    - Q8_0    (id=8,  34 B / 32 weights,  d at [0:2])
    - Q2_0    (id=42, 18 B / 64 weights,  d at [0:2])
    - IQ1_S   (id=19, 50 B / 256 weights, d at [0:2])
    - IQ1_M   (id=29, 56 B / 256 weights, d packed in top 4 bits of 4x uint16 scales at [48:56])
    - IQ2_XXS (id=16, 66 B / 256 weights, d at [0:2])
    - IQ2_XS  (id=17, 74 B / 256 weights, d at [0:2])
    - IQ2_S   (id=22, 82 B / 256 weights, d at [0:2])
    - IQ3_XXS (id=18, 98 B / 256 weights, d at [0:2])
    - IQ3_S   (id=21, 110 B / 256 weights, d at [0:2])
    - Q3_K    (id=11, 110 B / 256 weights, d at [108:110]; + full differentiable sc via spingguf_codecs)
  Bi-homogeneous FP16 super-scales (d, dmin) (Theorem 4b):
    - Q2_K    (id=10, 84 B / 256 weights,  d at [80:82], dmin at [82:84])
    - Q4_K    (id=12, 144 B / 256 weights, d at [0:2],   dmin at [2:4])
    - Q5_K    (id=13, 176 B / 256 weights, d at [0:2],   dmin at [2:4])

Includes a minimal zero-crash GGUF v2/v3 header reader so unknown newer GGML type IDs
(like Q2_0=42) never crash `gguf.GGUFReader`.
"""

from __future__ import annotations

import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import quants as gq

from nagi_quant.gguf_codecs import (
    _ste_fp16,
    _ste_round_clamp,
    pack_q3_k,
    unpack_q2_k,
    unpack_q3_k,
)

# Canonical GGML integer type IDs (ggml-org/llama.cpp constants.py)
TYPE_F32 = 0
TYPE_F16 = 1
TYPE_Q8_0 = 8
TYPE_Q2_K = 10
TYPE_Q3_K = 11
TYPE_Q4_K = 12
TYPE_Q5_K = 13
TYPE_Q6_K = 14
TYPE_IQ2_XXS = 16
TYPE_IQ2_XS = 17
TYPE_IQ3_XXS = 18
TYPE_IQ1_S = 19
TYPE_IQ3_S = 21
TYPE_IQ2_S = 22
TYPE_IQ4_XS = 23
TYPE_IQ1_M = 29
TYPE_BF16 = 30
TYPE_Q2_0 = 42

# (block_size_weights, block_bytes, d_offset_or_None_for_IQ1_M)
HOMOGENEOUS_SPECS: Dict[int, Tuple[int, int, Optional[int]]] = {
    TYPE_Q8_0: (32, 34, 0),
    TYPE_Q2_0: (64, 18, 0),
    TYPE_IQ1_S: (256, 50, 0),
    TYPE_IQ1_M: (256, 56, None),
    TYPE_IQ2_XXS: (256, 66, 0),
    TYPE_IQ2_XS: (256, 74, 0),
    TYPE_IQ2_S: (256, 82, 0),
    TYPE_IQ3_XXS: (256, 98, 0),
    TYPE_IQ3_S: (256, 110, 0),
    TYPE_Q3_K: (256, 110, 108),
    TYPE_IQ4_XS: (256, 136, 0),
    TYPE_Q6_K: (256, 210, 208),
}

# (block_size_weights, block_bytes, d_off, dmin_off, n_sub, sub_len)
BIHOMOGENEOUS_SPECS: Dict[int, Tuple[int, int, int, int, int, int]] = {
    TYPE_Q2_K: (256, 84, 80, 82, 16, 16),
    TYPE_Q4_K: (256, 144, 0, 2, 8, 32),
    TYPE_Q5_K: (256, 176, 0, 2, 8, 32),
}

BLOCK_SPECS_ALL: Dict[int, Tuple[int, int]] = {
    TYPE_F32: (1, 4),
    TYPE_F16: (1, 2),
    TYPE_BF16: (1, 2),
    **{k: (v[0], v[1]) for k, v in BIHOMOGENEOUS_SPECS.items()},
    **{k: (v[0], v[1]) for k, v in HOMOGENEOUS_SPECS.items()},
}

TYPE_NAMES: Dict[int, str] = {
    TYPE_F32: "F32",
    TYPE_F16: "F16",
    TYPE_BF16: "BF16",
    TYPE_Q8_0: "Q8_0",
    TYPE_Q2_0: "Q2_0",
    TYPE_Q2_K: "Q2_K",
    TYPE_Q3_K: "Q3_K",
    TYPE_Q4_K: "Q4_K",
    TYPE_Q5_K: "Q5_K",
    TYPE_Q6_K: "Q6_K",
    TYPE_IQ1_S: "IQ1_S",
    TYPE_IQ1_M: "IQ1_M",
    TYPE_IQ2_XXS: "IQ2_XXS",
    TYPE_IQ2_XS: "IQ2_XS",
    TYPE_IQ2_S: "IQ2_S",
    TYPE_IQ3_XXS: "IQ3_XXS",
    TYPE_IQ3_S: "IQ3_S",
    TYPE_IQ4_XS: "IQ4_XS",
}


# ---------------------------------------------------------------------------
# Minimal Zero-Crash GGUF v2/v3 Binary Header Reader (handles Q2_0=42 cleanly)
# ---------------------------------------------------------------------------

@dataclass
class GGUFTensorInfo:
    name: str
    dims_gguf: Tuple[int, ...]  # column-major dims stored in GGUF (ne0, ne1, ...)
    qtype_id: int
    rel_offset: int
    data_offset: int
    n_elements: int
    n_bytes: int

    @property
    def shape_py(self) -> Tuple[int, ...]:
        """Row-major PyTorch/NumPy shape (reversed GGUF dims)."""
        return tuple(reversed(self.dims_gguf))


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


_SCALAR_FMT = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_kv_val(f: BinaryIO, vtype: int, keep_arrays: bool = False) -> Any:
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[elem_type]
            raw = f.read(count * sz)
            if keep_arrays and count <= 512:
                return list(struct.unpack("<" + fmt[1] * count, raw))
            return f"<array[{count}] type={elem_type}>"
        if elem_type == 8:
            if keep_arrays and count <= 512:
                return [_read_str(f) for _ in range(count)]
            for _ in range(count):
                n = _read_u64(f)
                f.seek(n, 1)
            return f"<str_array[{count}]>"
        vals = [_read_kv_val(f, elem_type, keep_arrays=False) for _ in range(count)]
        return vals if (keep_arrays and count <= 512) else f"<array[{count}]>"
    fmt, sz = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(sz))[0]


def read_gguf_index(path: Path) -> Tuple[Dict[str, Any], Dict[str, GGUFTensorInfo]]:
    """Parse any GGUF v2/v3 metadata + tensor byte offsets without failing on newer GGML type IDs."""
    kv: Dict[str, Any] = {}
    tensors_raw: List[Tuple[str, Tuple[int, ...], int, int]] = []
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic!r}"
        version = _read_u32(f)
        assert version in (2, 3), f"Unsupported GGUF version: {version}"
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            keep = not key.startswith("tokenizer.ggml.")
            kv[key] = _read_kv_val(f, vtype, keep_arrays=keep)
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = tuple(_read_u64(f) for _ in range(ndims))
            qtype_id = _read_u32(f)
            rel_off = _read_u64(f)
            tensors_raw.append((name, dims, qtype_id, rel_off))
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align

    tensors: Dict[str, GGUFTensorInfo] = {}
    for name, dims, qtype_id, rel_off in tensors_raw:
        n_elem = 1
        for d in dims:
            n_elem *= d
        if qtype_id in BLOCK_SPECS_ALL:
            bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
            n_bytes = (n_elem // bsz) * bbytes
        else:
            qenum = gguf.GGMLQuantizationType(qtype_id)
            bsz, bbytes = gguf.GGML_QUANT_SIZES[qenum]
            n_bytes = (n_elem // bsz) * bbytes
        tensors[name] = GGUFTensorInfo(
            name=name,
            dims_gguf=dims,
            qtype_id=qtype_id,
            rel_offset=rel_off,
            data_offset=data_start + rel_off,
            n_elements=n_elem,
            n_bytes=n_bytes,
        )
    return kv, tensors


def read_tensor_raw(f: BinaryIO, info: GGUFTensorInfo) -> np.ndarray:
    f.seek(info.data_offset)
    return np.frombuffer(f.read(info.n_bytes), dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Dequantization & Bit-Exact Scale Packing for ALL 11 Formats (incl. Q2_0=42)
# ---------------------------------------------------------------------------

def dequantize_q2_0_blocks(blocks: np.ndarray) -> np.ndarray:
    """Bit-exact upstream gguf.quants.Q2_0.dequantize_blocks (id=42, 18 B / 64 weights)."""
    n_blocks = blocks.shape[0]
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)  # (N, 1)
    qs = blocks[:, 2:18]  # (N, 16)
    qs = qs.reshape(n_blocks, 16, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8)
    qs = (qs & np.uint8(0x03)).reshape(n_blocks, 64).astype(np.int8) - np.int8(1)
    return (d * qs.astype(np.float32)).astype(np.float32, copy=False)


def dequantize_iq4_xs(blocks: np.ndarray) -> np.ndarray:
    """Bit-exact IQ4_XS dequantizer (id=23, 136 B / 256 weights)."""
    raw = (
        np.frombuffer(blocks, dtype=np.uint8)
        if isinstance(blocks, (bytes, bytearray, memoryview))
        else np.ascontiguousarray(blocks, dtype=np.uint8)
    ).reshape(-1, 136)
    return gq.dequantize(raw, gguf.GGMLQuantizationType.IQ4_XS).astype(np.float32, copy=False)


def dequantize_blocks_any(blocks: np.ndarray, qtype_id: int) -> np.ndarray:
    if qtype_id == TYPE_Q2_0:
        return dequantize_q2_0_blocks(blocks)
    qenum = gguf.GGMLQuantizationType(qtype_id)
    return gq.dequantize(blocks, qenum).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# GPU-Vectorized Bit-Exact PyTorch Dequantizer for ALL 11 GGML Formats
# ---------------------------------------------------------------------------

_IQ_TABLE_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_torch_tables(device: torch.device) -> Dict[str, Any]:
    key = str(device)
    if key in _IQ_TABLE_CACHE:
        return _IQ_TABLE_CACHE[key]

    iq_types = [
        (TYPE_IQ1_S, gq.IQ1_S, gguf.GGMLQuantizationType.IQ1_S),
        (TYPE_IQ1_M, gq.IQ1_M, gguf.GGMLQuantizationType.IQ1_M),
        (TYPE_IQ2_XXS, gq.IQ2_XXS, gguf.GGMLQuantizationType.IQ2_XXS),
        (TYPE_IQ2_XS, gq.IQ2_XS, gguf.GGMLQuantizationType.IQ2_XS),
        (TYPE_IQ2_S, gq.IQ2_S, gguf.GGMLQuantizationType.IQ2_S),
        (TYPE_IQ3_XXS, gq.IQ3_XXS, gguf.GGMLQuantizationType.IQ3_XXS),
        (TYPE_IQ3_S, gq.IQ3_S, gguf.GGMLQuantizationType.IQ3_S),
    ]
    grids: Dict[int, torch.Tensor] = {}
    for qid, cls, qenum in iq_types:
        if cls.grid is None:
            bbytes = gguf.GGML_QUANT_SIZES[qenum][1]
            gq.dequantize(np.zeros((1, bbytes), dtype=np.uint8), qenum)
        assert cls.grid is not None
        g = np.ascontiguousarray(cls.grid.reshape(-1, cls.grid.shape[-1]), dtype=np.float32)
        grids[qid] = torch.from_numpy(g).to(device=device, dtype=torch.float32)

    ks_u8 = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8)  # (128,)
    bits8 = np.arange(8, dtype=np.uint8)
    ks_bits = ((ks_u8[:, None] >> bits8[None, :]) & 1)
    ksigns_pm1 = np.where(ks_bits == 0, 1.0, -1.0).astype(np.float32)
    mask_to_sidx = np.full(256, -1, dtype=np.int64)
    for idx_s, mbyte in enumerate(ks_u8.tolist()):
        mask_to_sidx[int(mbyte)] = idx_s

    all_u8 = np.arange(256, dtype=np.uint8)
    all_bits = ((all_u8[:, None] >> bits8[None, :]) & 1)
    byte_pm1 = np.where(all_bits == 0, 1.0, -1.0).astype(np.float32)

    ksigns_t = torch.from_numpy(ksigns_pm1).to(device=device, dtype=torch.float32)
    byte_t = torch.from_numpy(byte_pm1).to(device=device, dtype=torch.float32)

    tbl = {
        "grids": grids,
        "grids_bf16": {qid: g.to(torch.bfloat16) for qid, g in grids.items()},
        "grid_norm2": {qid: g.square().sum(dim=-1) for qid, g in grids.items()},
        "ksigns_pm1": ksigns_t,
        "ksigns_pm1_bf16": ksigns_t.to(torch.bfloat16),
        "byte_pm1": byte_t,
        "byte_pm1_bf16": byte_t.to(torch.bfloat16),
        "mask_to_sidx": torch.from_numpy(mask_to_sidx).to(device=device, dtype=torch.int64),
        "s0246": torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=device),
        "s04": torch.tensor([0, 4], dtype=torch.int32, device=device),
        "s0369": torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=device),
        "s12840": torch.tensor([12, 8, 4, 0], dtype=torch.int32, device=device),
        "s07": torch.arange(8, dtype=torch.int32, device=device),
        "s07_u8": torch.arange(8, dtype=torch.uint8, device=device),
        "s07_i64": torch.arange(8, dtype=torch.int64, device=device),
        "s071421": torch.tensor([0, 7, 14, 21], dtype=torch.int64, device=device),
        "kvalues_iq4nl": torch.tensor(gq.IQ4_NL.kvalues, dtype=torch.float32, device=device),
        "s_iq4_h": torch.arange(0, 16, 2, dtype=torch.int32, device=device),
    }
    _IQ_TABLE_CACHE[key] = tbl
    return tbl


def _u16_le(b: torch.Tensor) -> torch.Tensor:
    return b[:, 0::2].to(torch.int32) | (b[:, 1::2].to(torch.int32) << 8)


def _u32_le(b: torch.Tensor) -> torch.Tensor:
    return (
        b[:, 0::4].to(torch.int64)
        | (b[:, 1::4].to(torch.int64) << 8)
        | (b[:, 2::4].to(torch.int64) << 16)
        | (b[:, 3::4].to(torch.int64) << 24)
    )


def _fp16_le(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).float()


def _q4k_scale_min_torch(scales_i32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # scales_i32: (N, 12) int32 -> (sc, mn) each (N, 8) float32 matching gguf.quants.Q4_K.get_scale_min
    s = scales_i32.reshape(scales_i32.shape[0], 3, 4)
    sd, sm, smd = s[:, 0, :], s[:, 1, :], s[:, 2, :]
    sc = torch.cat([sd & 0x3F, (smd & 0x0F) | ((sd >> 2) & 0x30)], dim=-1).float()
    mn = torch.cat([sm & 0x3F, (smd >> 4) | ((sm >> 2) & 0x30)], dim=-1).float()
    return sc, mn


def _dequant_chunk_torch(b: torch.Tensor, qtype_id: int, tbl: Dict[str, Any]) -> torch.Tensor:
    n = b.shape[0]
    if qtype_id == TYPE_Q8_0:
        d = _fp16_le(b[:, :2])
        x = b[:, 2:34].view(torch.int8).float()
        return d * x
    if qtype_id == TYPE_Q2_0:
        d = _fp16_le(b[:, :2])
        qs = (b[:, 2:18].to(torch.int32).unsqueeze(-1) >> tbl["s0246"]) & 3
        return d * (qs.reshape(n, 64) - 1).float()
    if qtype_id == TYPE_Q2_K:
        scales = b[:, :16].to(torch.int32)
        qs_raw = b[:, 16:80].to(torch.int32)
        d = _fp16_le(b[:, 80:82])
        dmin = _fp16_le(b[:, 82:84])
        dl = (d * (scales & 0x0F).float()).reshape(n, 16, 1)
        ml = (dmin * (scales >> 4).float()).reshape(n, 16, 1)
        qs = ((qs_raw.reshape(n, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 3).reshape(n, 16, 16).float()
        return (dl * qs - ml).reshape(n, 256)
    if qtype_id == TYPE_Q4_K:
        d = _fp16_le(b[:, :2])
        dmin = _fp16_le(b[:, 2:4])
        sc, mn = _q4k_scale_min_torch(b[:, 4:16].to(torch.int32))
        dl = (d * sc).reshape(n, 8, 1)
        ml = (dmin * mn).reshape(n, 8, 1)
        qs = ((b[:, 16:144].to(torch.int32).reshape(n, 4, 1, 32) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(n, 8, 32).float()
        return (dl * qs - ml).reshape(n, 256)
    if qtype_id == TYPE_Q5_K:
        d = _fp16_le(b[:, :2])
        dmin = _fp16_le(b[:, 2:4])
        sc, mn = _q4k_scale_min_torch(b[:, 4:16].to(torch.int32))
        dl = (d * sc).reshape(n, 8, 1)
        ml = (dmin * mn).reshape(n, 8, 1)
        qh = ((b[:, 16:48].to(torch.int32).reshape(n, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)) & 0x01).reshape(n, 8, 32)
        ql = ((b[:, 48:176].to(torch.int32).reshape(n, 4, 1, 32) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(n, 8, 32)
        q = (ql | (qh << 4)).float()
        return (dl * q - ml).reshape(n, 256)
    if qtype_id == TYPE_Q3_K:
        hmask = b[:, :32].to(torch.int32)
        qs = b[:, 32:96].to(torch.int32)
        sc_raw = b[:, 96:108].to(torch.int32)
        d = _fp16_le(b[:, 108:110])
        lsc = (sc_raw[:, :8].reshape(n, 1, 8) >> tbl["s04"].reshape(1, 2, 1)).reshape(n, 16)
        hsc = (sc_raw[:, 8:12].reshape(n, 1, 4) >> tbl["s0246"].reshape(1, 4, 1)).reshape(n, 16)
        sc = (((lsc & 0x0F) | ((hsc & 0x03) << 4)) - 32).float()
        dl = (d * sc).reshape(n, 16, 1)
        ql = (qs.reshape(n, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)).reshape(n, 16, 16) & 3
        qh = ((hmask.reshape(n, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)).reshape(n, 16, 16) & 1) ^ 1
        q = (ql - (qh << 2)).float()
        return (dl * q).reshape(n, 256)
    if qtype_id == TYPE_IQ1_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:34].to(torch.int32)
        qh = _u16_le(b[:, 34:50])
        dl = (d * (2 * ((qh >> 12) & 7) + 1).float()).reshape(n, 8, 1, 1)
        dv = float(gq.IQ1_S.delta)
        delta = torch.where((qh & 0x8000) == 0, dv, -dv).reshape(n, 8, 1, 1)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s0369"].reshape(1, 1, 4)) & 7).reshape(n, 32)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ1_S][idx].reshape(n, 8, 4, 8)
        return (dl * (grid + delta)).reshape(n, 256)
    if qtype_id == TYPE_IQ1_M:
        qs = b[:, :32].to(torch.int32)
        qh = b[:, 32:48].to(torch.int32)
        scales = _u16_le(b[:, 48:56])
        dn = (scales & 0xF000) >> tbl["s12840"].reshape(1, 4)
        d_u16 = dn[:, 0] | dn[:, 1] | dn[:, 2] | dn[:, 3]
        d_bytes = torch.stack((d_u16 & 0xFF, (d_u16 >> 8) & 0xFF), dim=-1).to(torch.uint8)
        d = _fp16_le(d_bytes)
        sc = ((scales.unsqueeze(-1) >> tbl["s0369"].reshape(1, 1, 4)) & 7).reshape(n, 16)
        dl = (d * (2 * sc + 1).float()).reshape(n, 8, 2, 1, 1)
        qh_nib = qh.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)
        idx = (qs | ((qh_nib & 7).reshape(n, 32) << 8)).long()
        dv = float(gq.IQ1_M.delta)
        delta = torch.where((qh_nib & 8) == 0, dv, -dv).reshape(n, 8, 2, 2, 1)
        grid = tbl["grids"][TYPE_IQ1_M][idx].reshape(n, 8, 2, 2, 8)
        return (dl * (grid + delta)).reshape(n, 256)
    if qtype_id == TYPE_IQ2_XXS:
        d = _fp16_le(b[:, :2])
        qs32 = _u32_le(b[:, 2:66]).reshape(n, 8, 2)
        db = (d * (0.5 + (qs32[..., 1] >> 28).float()) * 0.25).reshape(n, 8, 1, 1)
        s_idx = ((qs32[..., 1].unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).long()
        signs = tbl["ksigns_pm1"][s_idx]
        g_idx = b[:, 2:66].reshape(n, 8, 8)[:, :, :4].long()
        grid = tbl["grids"][TYPE_IQ2_XXS][g_idx]
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ2_XS:
        d = _fp16_le(b[:, :2])
        qs16 = _u16_le(b[:, 2:66])
        sc_b = b[:, 66:74].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 16)
        db = (d * (0.5 + sc.float()) * 0.25).reshape(n, 16, 1, 1)
        signs = tbl["ksigns_pm1"][(qs16 >> 9).long()].reshape(n, 16, 2, 8)
        grid = tbl["grids"][TYPE_IQ2_XS][(qs16 & 511).long()].reshape(n, 16, 2, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ2_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:34].to(torch.int32)
        signs_b = b[:, 34:66].long()
        qh = b[:, 66:74].to(torch.int32)
        sc_b = b[:, 74:82].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 16)
        db = (d * (0.5 + sc.float()) * 0.25).reshape(n, 16, 1, 1)
        signs = tbl["byte_pm1"][signs_b].reshape(n, 16, 2, 8)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s0246"].reshape(1, 1, 4)) & 3).reshape(n, 32)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ2_S][idx].reshape(n, 16, 2, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ3_XXS:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:66].long()
        sc32 = _u32_le(b[:, 66:98])
        db = (d * (0.5 + (sc32 >> 28).float()) * 0.5).reshape(n, 8, 1, 1)
        s_idx = ((sc32.unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).long()
        signs = tbl["ksigns_pm1"][s_idx]
        grid = tbl["grids"][TYPE_IQ3_XXS][qs].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ3_S:
        d = _fp16_le(b[:, :2])
        qs = b[:, 2:66].to(torch.int32)
        qh = b[:, 66:74].to(torch.int32)
        signs_b = b[:, 74:106].long()
        sc_b = b[:, 106:110].to(torch.int32)
        sc = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 8)
        db = (d * (1.0 + 2.0 * sc.float())).reshape(n, 8, 1, 1)
        signs = tbl["byte_pm1"][signs_b].reshape(n, 8, 4, 8)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s07"].reshape(1, 1, 8)) & 1).reshape(n, 64)
        idx = (qs | (qh_sh << 8)).long()
        grid = tbl["grids"][TYPE_IQ3_S][idx].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(n, 256)
    if qtype_id == TYPE_IQ4_XS:
        d = _fp16_le(b[:, :2])
        sh = _u16_le(b[:, 2:4])  # (n, 1)
        sl = b[:, 4:8].to(torch.int32)
        sl_nib = ((sl.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n, 8)
        sh_2 = (sh >> tbl["s_iq4_h"].reshape(1, 8)) & 0x03
        sc = ((sl_nib | (sh_2 << 4)) - 32).float()
        dl = (d * sc).reshape(n, 8, 1)
        qs = ((b[:, 8:136].to(torch.int32).reshape(n, 8, 1, 16) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(n, 8, 32).long()
        vals = tbl["kvalues_iq4nl"][qs]
        return (dl * vals).reshape(n, 256)
    if qtype_id == TYPE_Q6_K:
        ql_b = b[:, :128].to(torch.int32)
        qh_b = b[:, 128:192].to(torch.int32)
        sc = b[:, 192:208].view(torch.int8).float()
        d = _fp16_le(b[:, 208:210])
        dl = (d * sc).reshape(n, 16, 1)
        ql = ((ql_b.reshape(n, 2, 1, 64) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(n, 8, 32)
        qh = ((qh_b.reshape(n, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 0x03).reshape(n, 8, 32)
        q = ((ql | (qh << 4)) - 32).reshape(n, 16, 16).float()
        return (dl * q).reshape(n, 256)
    raise ValueError(f"Unsupported qtype_id for torch dequantize: {qtype_id}")


@torch.no_grad()
def dequantize_blocks_torch(
    blocks_u8: np.ndarray,
    qtype_id: int,
    device: torch.device,
    out_dtype: torch.dtype = torch.float32,
    chunk_blocks: int = 262_144,
) -> torch.Tensor:
    """Bit-exact GPU-vectorized dequantizer for all 11 GGML formats (400x faster than CPU numpy)."""
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, bbytes)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    out = torch.empty((n, bsz), device=device, dtype=out_dtype)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        b_t = torch.from_numpy(blocks[start:end]).to(device=device, non_blocking=False)
        w = _dequant_chunk_torch(b_t, qtype_id, tbl)
        out[start:end] = w.to(out_dtype)
    return out


@torch.no_grad()
def unpack_bihomogeneous_parts_torch(
    blocks_u8: np.ndarray,
    qtype_id: int,
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_blocks: int = 262_144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-compact bit-exact split (pos_base [N, n_sub, sub_len], neg_sub [N, n_sub, 1], d, dmin) for Q2_K/Q4_K/Q5_K."""
    bsz, bbytes, _, _, n_sub, sub_len = BIHOMOGENEOUS_SPECS[qtype_id]
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, bbytes)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    pos_out = torch.empty((n, n_sub, sub_len), device=device, dtype=out_dtype)
    neg_out = torch.empty((n, n_sub, 1), device=device, dtype=out_dtype)
    d_out = torch.empty((n,), device=device, dtype=torch.float32)
    dm_out = torch.empty((n,), device=device, dtype=torch.float32)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        m = end - start
        b = torch.from_numpy(blocks[start:end]).to(device=device)
        if qtype_id == TYPE_Q2_K:
            scales = b[:, :16].to(torch.int32)
            qs_raw = b[:, 16:80].to(torch.int32)
            d = _fp16_le(b[:, 80:82])
            dmin = _fp16_le(b[:, 82:84])
            dl = (d * (scales & 0x0F).float()).reshape(m, 16, 1)
            ml = (dmin * (scales >> 4).float()).reshape(m, 16, 1)
            qs = ((qs_raw.reshape(m, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)) & 3).reshape(m, 16, 16).float()
        elif qtype_id == TYPE_Q4_K:
            d = _fp16_le(b[:, :2])
            dmin = _fp16_le(b[:, 2:4])
            sc, mn = _q4k_scale_min_torch(b[:, 4:16].to(torch.int32))
            dl = (d * sc).reshape(m, 8, 1)
            ml = (dmin * mn).reshape(m, 8, 1)
            qs = ((b[:, 16:144].to(torch.int32).reshape(m, 4, 1, 32) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(m, 8, 32).float()
        elif qtype_id == TYPE_Q5_K:
            d = _fp16_le(b[:, :2])
            dmin = _fp16_le(b[:, 2:4])
            sc, mn = _q4k_scale_min_torch(b[:, 4:16].to(torch.int32))
            dl = (d * sc).reshape(m, 8, 1)
            ml = (dmin * mn).reshape(m, 8, 1)
            qh = ((b[:, 16:48].to(torch.int32).reshape(m, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)) & 0x01).reshape(m, 8, 32)
            ql = ((b[:, 48:176].to(torch.int32).reshape(m, 4, 1, 32) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(m, 8, 32)
            qs = (ql | (qh << 4)).float()
        else:
            raise ValueError(f"Not a bi-homogeneous K-quant: {qtype_id}")
        pos_out[start:end] = (dl * qs).to(out_dtype)
        neg_out[start:end] = ml.to(out_dtype)
        d_out[start:end] = d.reshape(m)
        dm_out[start:end] = dmin.reshape(m)
    return pos_out, neg_out, d_out, dm_out


@torch.no_grad()
def unpack_q3_k_torch(
    blocks_u8: np.ndarray,
    device: torch.device,
    chunk_blocks: int = 262_144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks = np.ascontiguousarray(blocks_u8, dtype=np.uint8).reshape(-1, 110)
    n = blocks.shape[0]
    tbl = _get_torch_tables(device)
    d_out = torch.empty((n,), device=device, dtype=torch.float32)
    sc_out = torch.empty((n, 16), device=device, dtype=torch.float32)
    q_out = torch.empty((n, 16, 16), device=device, dtype=torch.int8)
    for start in range(0, n, chunk_blocks):
        end = min(n, start + chunk_blocks)
        m = end - start
        b = torch.from_numpy(blocks[start:end]).to(device=device)
        hmask = b[:, :32].to(torch.int32)
        qs = b[:, 32:96].to(torch.int32)
        sc_raw = b[:, 96:108].to(torch.int32)
        d = _fp16_le(b[:, 108:110]).reshape(m)
        lsc = (sc_raw[:, :8].reshape(m, 1, 8) >> tbl["s04"].reshape(1, 2, 1)).reshape(m, 16)
        hsc = (sc_raw[:, 8:12].reshape(m, 1, 4) >> tbl["s0246"].reshape(1, 4, 1)).reshape(m, 16)
        sc = (((lsc & 0x0F) | ((hsc & 0x03) << 4)) - 32).float()
        ql = (qs.reshape(m, 2, 1, 32) >> tbl["s0246"].reshape(1, 1, 4, 1)).reshape(m, 16, 16) & 3
        qh = ((hmask.reshape(m, 1, 1, 32) >> tbl["s07"].reshape(1, 1, 8, 1)).reshape(m, 16, 16) & 1) ^ 1
        q = (ql - (qh << 2)).to(torch.int8)
        d_out[start:end] = d
        sc_out[start:end] = sc
        q_out[start:end] = q
    return d_out, sc_out, q_out


def unpack_super_d(blocks: np.ndarray, qtype_id: int) -> np.ndarray:
    """Extract FP16 super-scale d (float32 shape (n_blocks,)) from raw uint8 blocks."""
    n = blocks.shape[0]
    if qtype_id == TYPE_IQ1_M:
        scales_u16 = np.ascontiguousarray(blocks[:, 48:56]).view(np.uint16).reshape(n, 4)
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16).reshape(1, 4)
        nibbles = (scales_u16 & np.uint16(0xF000)) >> shifts
        d_u16 = nibbles[:, 0] | nibbles[:, 1] | nibbles[:, 2] | nibbles[:, 3]
        return d_u16.view(np.float16).astype(np.float32).reshape(n)
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    assert blocks.shape[1] == bbytes and off is not None
    return np.ascontiguousarray(blocks[:, off : off + 2]).view(np.float16).astype(np.float32).reshape(n)


def pack_super_d_inplace(blocks: np.ndarray, qtype_id: int, d_new: np.ndarray) -> np.ndarray:
    """Return copy of raw uint8 blocks with ONLY the FP16 super-scale d updated bit-exactly."""
    out = blocks.copy()
    n = out.shape[0]
    d_f16 = np.asarray(d_new, dtype=np.float32).reshape(n).astype(np.float16)
    if qtype_id == TYPE_IQ1_M:
        d_u16 = d_f16.view(np.uint16).reshape(n, 1)
        scales_u16 = np.ascontiguousarray(out[:, 48:56]).view(np.uint16).reshape(n, 4).copy()
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16).reshape(1, 4)
        new_hi = (d_u16 << shifts) & np.uint16(0xF000)
        scales_u16 = (scales_u16 & np.uint16(0x0FFF)) | new_hi
        out[:, 48:56] = scales_u16.view(np.uint8).reshape(n, 8)
        return out
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    assert out.shape[1] == bbytes and off is not None
    out[:, off : off + 2] = d_f16.reshape(n, 1).view(np.uint8)
    return out


class UniversalHomogeneousLinear(nn.Module):
    """Bit-exact differentiable super-scale recalibration for ANY homogeneous GGML format (Theorem 4a)."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        qtype_id: int,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        bsz, bbytes, _ = HOMOGENEOUS_SPECS[qtype_id]
        assert in_features % bsz == 0, f"in_features={in_features} not divisible by block={bsz}"
        n_blocks = out_features * (in_features // bsz)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, bbytes)

        self.qtype_id = qtype_id
        self.block_size = bsz
        self.block_bytes = bbytes
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        d_orig = unpack_super_d(blocks_u8, qtype_id)
        w_base = dequantize_blocks_torch(blocks_u8, qtype_id, device=device, out_dtype=compute_dtype)

        self.register_buffer("w_base", w_base)
        self.register_buffer("d_orig", torch.from_numpy(d_orig).to(device=device, dtype=torch.float32))
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))

    def dequant_weight(self) -> torch.Tensor:
        d_new = _ste_fp16(self.d_orig * self.d_mult)
        safe_d = torch.where(self.d_orig != 0.0, self.d_orig, torch.ones_like(self.d_orig))
        ratio = torch.where(self.d_orig != 0.0, d_new / safe_d, torch.ones_like(d_new))
        w = self.w_base * ratio.to(self.w_base.dtype).unsqueeze(1)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float32)
        return pack_super_d_inplace(self._raw_blocks_cpu, self.qtype_id, d_new).reshape(-1)


class UniversalBiHomogeneousKLinear(nn.Module):
    """Memory-compact bit-exact differentiable (d, dmin) super-scale recalibration for Q2_K, Q4_K, Q5_K (Theorem 4b)."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        qtype_id: int,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        bsz, bbytes, d_off, dmin_off, _, _ = BIHOMOGENEOUS_SPECS[qtype_id]
        assert in_features % bsz == 0
        n_blocks = out_features * (in_features // bsz)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, bbytes)
        pos_base, neg_sub, d_t, dmin_t = unpack_bihomogeneous_parts_torch(blocks_u8, qtype_id, device=device, out_dtype=compute_dtype)

        self.qtype_id = qtype_id
        self.d_off = d_off
        self.dmin_off = dmin_off
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        self.register_buffer("pos_base", pos_base)
        self.register_buffer("neg_sub", neg_sub)
        self.register_buffer("d_orig", d_t)
        self.register_buffer("dmin_orig", dmin_t)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.dmin_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))

    def dequant_weight(self) -> torch.Tensor:
        d_new = _ste_fp16(self.d_orig * self.d_mult)
        dmin_new = _ste_fp16(self.dmin_orig * self.dmin_mult)
        safe_d = torch.where(self.d_orig != 0.0, self.d_orig, torch.ones_like(self.d_orig))
        safe_dm = torch.where(self.dmin_orig != 0.0, self.dmin_orig, torch.ones_like(self.dmin_orig))
        r_d = torch.where(self.d_orig != 0.0, d_new / safe_d, torch.ones_like(d_new))
        r_dm = torch.where(self.dmin_orig != 0.0, dmin_new / safe_dm, torch.ones_like(dmin_new))
        w = self.pos_base * r_d.to(self.pos_base.dtype)[:, None, None] - self.neg_sub * r_dm.to(self.neg_sub.dtype)[:, None, None]
        return w.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        out = self._raw_blocks_cpu.copy()
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16).reshape(self.n_blocks, 1).view(np.uint8)
        dm_new = (self.dmin_orig * self.dmin_mult).detach().cpu().numpy().astype(np.float16).reshape(self.n_blocks, 1).view(np.uint8)
        out[:, self.d_off : self.d_off + 2] = d_new
        out[:, self.dmin_off : self.dmin_off + 2] = dm_new
        return out.reshape(-1)


UniversalBiHomogeneousQ2KLinear = UniversalBiHomogeneousKLinear


class DifferentiableQ3KSubscaleLinear(nn.Module):
    """High-leverage Q3_K LM-head / projection layer: AdamW on FP16 d + SalientRMSMomentum on 6-bit sc."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 110)
        d_t, sc_t, q_t = unpack_q3_k_torch(blocks_u8, device=device)

        self.qtype_id = TYPE_Q3_K
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_buf", q_t)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.sc = nn.Parameter(sc_t)

    def dequant_weight(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult).to(self.compute_dtype)
        sc_eff = _ste_round_clamp(self.sc, -32.0, 31.0).to(self.compute_dtype)
        w = (d_eff[:, None, None] * sc_eff[:, :, None]) * self.q_buf.to(self.compute_dtype)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant_weight().to(x.dtype)
        return F.linear(x, w)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        d_new = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float32)
        sc_new = self.sc.detach().cpu().numpy().astype(np.float32)
        q_cpu = self.q_buf.detach().cpu().numpy().astype(np.float32)
        return pack_q3_k(d_new, sc_new, q_cpu).reshape(-1)


def make_post_rco_linear(
    raw_bytes: np.ndarray,
    qtype_id: int,
    out_features: int,
    in_features: int,
    device: torch.device,
    train_q3k_subscales: bool = False,
    bottleneck_mode: bool = False,
    train_lattice_codes: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    if qtype_id in BIHOMOGENEOUS_SPECS:
        return UniversalBiHomogeneousKLinear(raw_bytes, qtype_id, out_features, in_features, device, compute_dtype)
    if qtype_id == TYPE_Q3_K and train_q3k_subscales:
        return DifferentiableQ3KSubscaleLinear(raw_bytes, out_features, in_features, device, compute_dtype)
    if bottleneck_mode:
        if qtype_id == TYPE_IQ2_S:
            return DifferentiableIQ2SLinear(raw_bytes, out_features, in_features, device, train_codes=train_lattice_codes, compute_dtype=compute_dtype)
        if qtype_id == TYPE_IQ2_XXS:
            return DifferentiableIQ2XXSLinear(raw_bytes, out_features, in_features, device, train_codes=train_lattice_codes, compute_dtype=compute_dtype)
        if qtype_id == TYPE_IQ3_S:
            return DifferentiableIQ3SLinear(raw_bytes, out_features, in_features, device, train_codes=train_lattice_codes, compute_dtype=compute_dtype)
        if qtype_id == TYPE_IQ3_XXS:
            return DifferentiableIQ3XXSLinear(raw_bytes, out_features, in_features, device, compute_dtype=compute_dtype)
        if qtype_id == TYPE_IQ4_XS:
            return DifferentiableIQ4XSLinear(raw_bytes, out_features, in_features, device, compute_dtype=compute_dtype)
    if qtype_id in HOMOGENEOUS_SPECS:
        return UniversalHomogeneousLinear(raw_bytes, qtype_id, out_features, in_features, device, compute_dtype)
    raise ValueError(f"Unsupported qtype_id for Post-RCO linear: {qtype_id}")


# ---------------------------------------------------------------------------
# T2b + T2c + T3c: Bottleneck Sub-Scale & Closed-Form Signed Lattice Modules
# ---------------------------------------------------------------------------

@torch.no_grad()
def project_unconstrained_lattice_torch(
    w_lat: torch.Tensor,
    cur_gidx: torch.Tensor,
    cur_signs_u8: torch.Tensor,
    qtype_id: int,
    hysteresis: float = 0.92,
    chunk_blocks: int = 16_384,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exact closed-form GPU global argmin (Lean 4 Theorem 2c) over ALL signed codewords:
      - IQ2_S: 1024 * 256 = 262,144 signed 8D codewords per tuple (0 branches!)
      - IQ3_S: 512 * 16 = 8,192 signed 4D codewords per tuple (0 branches!)
    Enforces strict monotone hysteresis (Lean 4 Theorem 5c) so zero oscillation can occur.
    """
    assert qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S)
    device = w_lat.device
    tbl = _get_torch_tables(device)
    grid = tbl["grids"][qtype_id]       # (1024, 8) or (512, 4)
    gnorm2 = tbl["grid_norm2"][qtype_id]  # (1024,) or (512,)
    byte_pm1 = tbl["byte_pm1"]          # (256, 8)
    s07_u8 = tbl["s07_u8"]

    n_blocks = w_lat.shape[0]
    new_gidx = cur_gidx.clone()
    new_signs = cur_signs_u8.clone()
    total_flips = 0

    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        m = end - start
        if qtype_id == TYPE_IQ2_S:
            # w_lat: (m, 32, 8), cur_gidx: (m, 32), cur_signs_u8: (m, 32)
            wl = w_lat[start:end].float()
            u_abs = wl.abs().reshape(-1, 8)
            scores = gnorm2.unsqueeze(0) - 2.0 * (u_abs @ grid.t())
            cand_g = scores.argmin(dim=-1).reshape(m, 32)
            cand_s_bit = (wl < 0.0)  # (m, 32, 8) bool
            cand_s_pm1 = torch.where(cand_s_bit, -1.0, 1.0)
            cand_vec = grid[cand_g] * cand_s_pm1

            cg = cur_gidx[start:end].long()
            cs_pm1 = byte_pm1[cur_signs_u8[start:end].long()]  # (m, 32, 8)
            cur_vec = grid[cg] * cs_pm1

            cand_err = (wl - cand_vec).square().sum(dim=-1)  # (m, 32)
            cur_err = (wl - cur_vec).square().sum(dim=-1)    # (m, 32)
            flip = cand_err < (hysteresis * cur_err)
            n_fl = int(flip.sum().item())
            if n_fl > 0:
                total_flips += n_fl
                cand_su8 = (cand_s_bit.to(torch.uint8) << s07_u8).sum(dim=-1).to(torch.uint8)
                new_gidx[start:end] = torch.where(flip, cand_g.to(cur_gidx.dtype), cur_gidx[start:end])
                new_signs[start:end] = torch.where(flip, cand_su8, cur_signs_u8[start:end])
        else:
            # TYPE_IQ3_S: w_lat (m, 64, 4), cur_gidx (m, 64), cur_signs_u8 (m, 32) -> 2 tuples/sign byte
            wl = w_lat[start:end].float()
            u_abs = wl.abs().reshape(-1, 4)
            scores = gnorm2.unsqueeze(0) - 2.0 * (u_abs @ grid.t())
            cand_g = scores.argmin(dim=-1).reshape(m, 64)
            cand_s_bit = (wl < 0.0)  # (m, 64, 4)
            cand_s_pm1 = torch.where(cand_s_bit, -1.0, 1.0)
            cand_vec = grid[cand_g] * cand_s_pm1

            cg = cur_gidx[start:end].long()
            cs_pm1 = byte_pm1[cur_signs_u8[start:end].long()].reshape(m, 64, 4)
            cur_vec = grid[cg] * cs_pm1

            cand_err = (wl - cand_vec).square().sum(dim=-1)  # (m, 64)
            cur_err = (wl - cur_vec).square().sum(dim=-1)    # (m, 64)
            flip = cand_err < (hysteresis * cur_err)
            n_fl = int(flip.sum().item())
            if n_fl > 0:
                total_flips += n_fl
                new_gidx[start:end] = torch.where(flip, cand_g.to(cur_gidx.dtype), cur_gidx[start:end])
                cur_s_bit = (cs_pm1 < 0.0)  # (m, 64, 4)
                merged_s_bit = torch.where(flip.unsqueeze(-1), cand_s_bit, cur_s_bit).reshape(m, 32, 8)
                new_signs[start:end] = (merged_s_bit.to(torch.uint8) << s07_u8).sum(dim=-1).to(torch.uint8)

    return new_gidx, new_signs, total_flips


@torch.no_grad()
def project_iq2_xxs_lattice_torch(
    w_lat: torch.Tensor,
    cur_gidx: torch.Tensor,
    cur_sidx: torch.Tensor,
    hysteresis: float = 0.92,
    chunk_blocks: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exact global argmin over ALL 256 * 128 = 32,768 parity-valid IQ2_XXS signed 8D codewords.

    For even natural sign parity, exact optimum is (argmin_g ||g||^2 - 2<|y|, g>, sign(y)).
    For odd natural sign parity, since |y_j| * g_j >= 0, every odd-sized flip set is dominated by
    the singleton flip j* = argmin_j (|y_j| * g_j), evaluated exactly across all 256 grid entries.
    """
    device = w_lat.device
    tbl = _get_torch_tables(device)
    grid = tbl["grids"][TYPE_IQ2_XXS]        # (256, 8)
    gnorm2 = tbl["grid_norm2"][TYPE_IQ2_XXS] # (256,)
    ksigns_pm1 = tbl["ksigns_pm1"]           # (128, 8)
    mask_to_sidx = tbl["mask_to_sidx"]       # (256,)
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)

    n_blocks = w_lat.shape[0]
    new_gidx = cur_gidx.clone()
    new_sidx = cur_sidx.clone()
    total_flips = 0

    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        m = end - start
        wl = w_lat[start:end].float().reshape(-1, 8)  # (C, 8), C = m * 32
        abs_y = wl.abs()
        neg = wl < 0.0
        odd = (neg.sum(dim=1) & 1).bool()

        # Even-parity exact score: ||g||^2 - 2 <|y|, g>
        scores = gnorm2.unsqueeze(0) - 2.0 * (abs_y @ grid.t())  # (C, 256)
        cand_g = scores.argmin(dim=1)
        final_neg = neg.clone()

        if odd.any():
            odd_idx = torch.nonzero(odd, as_tuple=False).squeeze(1)
            abs_odd = abs_y[odd_idx]  # (O, 8)
            # Exact singleton flip penalty across ALL 256 grid entries (zero top-K approximation!)
            dot_c = abs_odd.unsqueeze(1) * grid.unsqueeze(0)  # (O, 256, 8)
            min_pen, min_j = dot_c.min(dim=2)  # (O, 256)
            odd_scores = scores[odd_idx] + 4.0 * min_pen
            best_g_odd = odd_scores.argmin(dim=1)  # (O,)
            flip_j = min_j[torch.arange(odd_idx.shape[0], device=device), best_g_odd]
            cand_g[odd_idx] = best_g_odd
            final_neg[odd_idx, flip_j] = ~final_neg[odd_idx, flip_j]

        mask_byte = (final_neg.to(torch.int64) * bit_w).sum(dim=1)
        cand_s = mask_to_sidx[mask_byte]
        cand_vec = grid[cand_g] * ksigns_pm1[cand_s]

        cg = cur_gidx[start:end].reshape(-1).long()
        cs = cur_sidx[start:end].reshape(-1).long()
        cur_vec = grid[cg] * ksigns_pm1[cs]

        cand_err = (wl - cand_vec).square().sum(dim=-1)
        cur_err = (wl - cur_vec).square().sum(dim=-1)
        flip = cand_err < (hysteresis * cur_err)
        n_fl = int(flip.sum().item())
        if n_fl > 0:
            total_flips += n_fl
            f_blk = flip.reshape(m, 8, 4)
            new_gidx[start:end] = torch.where(f_blk, cand_g.reshape(m, 8, 4).to(cur_gidx.dtype), cur_gidx[start:end])
            new_sidx[start:end] = torch.where(f_blk, cand_s.reshape(m, 8, 4).to(cur_sidx.dtype), cur_sidx[start:end])

    return new_gidx, new_sidx, total_flips


@torch.no_grad()
def _compute_iq_q_int8(
    qtype_id: int,
    gidx: torch.Tensor,
    signs_or_sidx: torch.Tensor,
    tbl: Dict[str, Any],
    chunk_blocks: int = 32_768,
) -> torch.Tensor:
    """Precompute bit-exact integer unit lattice weights in int8 ([-62, +62] fits int8 with 0.0 error!)."""
    n_blocks = gidx.shape[0]
    device = gidx.device
    if qtype_id == TYPE_IQ2_S:
        out = torch.empty((n_blocks, 16, 2, 8), device=device, dtype=torch.int8)
        for s in range(0, n_blocks, chunk_blocks):
            e = min(n_blocks, s + chunk_blocks)
            q = tbl["grids"][TYPE_IQ2_S][gidx[s:e].long()] * tbl["byte_pm1"][signs_or_sidx[s:e].long()]
            out[s:e] = q.reshape(e - s, 16, 2, 8).to(torch.int8)
        return out
    if qtype_id == TYPE_IQ3_S:
        out = torch.empty((n_blocks, 8, 4, 8), device=device, dtype=torch.int8)
        for s in range(0, n_blocks, chunk_blocks):
            e = min(n_blocks, s + chunk_blocks)
            q = tbl["grids"][TYPE_IQ3_S][gidx[s:e].long()] * tbl["byte_pm1"][signs_or_sidx[s:e].long()].reshape(e - s, 64, 4)
            out[s:e] = q.reshape(e - s, 8, 4, 8).to(torch.int8)
        return out
    if qtype_id == TYPE_IQ3_XXS:
        out = torch.empty((n_blocks, 8, 4, 8), device=device, dtype=torch.int8)
        for s in range(0, n_blocks, chunk_blocks):
            e = min(n_blocks, s + chunk_blocks)
            q = tbl["grids"][TYPE_IQ3_XXS][gidx[s:e].long()].reshape(e - s, 8, 4, 8) * tbl["ksigns_pm1"][signs_or_sidx[s:e].long()]
            out[s:e] = q.to(torch.int8)
        return out
    if qtype_id == TYPE_IQ2_XXS:
        out = torch.empty((n_blocks, 8, 4, 8), device=device, dtype=torch.int8)
        for s in range(0, n_blocks, chunk_blocks):
            e = min(n_blocks, s + chunk_blocks)
            q = tbl["grids"][TYPE_IQ2_XXS][gidx[s:e].long()] * tbl["ksigns_pm1"][signs_or_sidx[s:e].long()]
            out[s:e] = q.to(torch.int8)
        return out
    raise ValueError(f"Unsupported IQ qtype for int8 cache: {qtype_id}")


class DifferentiableIQ2SLinear(nn.Module):
    """Fast bit-exact IQ2_S (82 B / 256 w): int8 unit cache + FP16 d + 16x 4-bit ls + real-weight-space T2c lattice."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        train_codes: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 82)
        tbl = _get_torch_tables(device)

        b_t = torch.from_numpy(blocks_u8).to(device=device)
        d_t = _fp16_le(b_t[:, :2]).reshape(n_blocks)
        qs = b_t[:, 2:34].to(torch.int32)
        signs_u8 = b_t[:, 34:66].contiguous()
        qh = b_t[:, 66:74].to(torch.int32)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s0246"].reshape(1, 1, 4)) & 3).reshape(n_blocks, 32)
        gidx = (qs | (qh_sh << 8)).to(torch.int16).contiguous()
        sc_b = b_t[:, 74:82].to(torch.int32)
        ls_init = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n_blocks, 16).float()
        q_int8 = _compute_iq_q_int8(TYPE_IQ2_S, gidx, signs_u8, tbl)

        self.qtype_id = TYPE_IQ2_S
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.train_codes = train_codes
        self.compute_dtype = compute_dtype

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_int8", q_int8)
        if train_codes:
            self.register_buffer("gidx", gidx)
            self.register_buffer("signs_u8", signs_u8)
            self._gidx_cpu: Optional[np.ndarray] = None
            self._signs_cpu: Optional[np.ndarray] = None
        else:
            self._gidx_cpu = gidx.cpu().numpy()
            self._signs_cpu = signs_u8.cpu().numpy()
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.ls = nn.Parameter(ls_init)
        self._w_grad_hook: Optional[Any] = None

    def _dequant_quantized(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult)
        sc_eff = _ste_round_clamp(self.ls, 0.0, 15.0)
        db = (d_eff[:, None] * (0.5 + sc_eff) * 0.25).to(self.compute_dtype).reshape(self.n_blocks, 16, 1, 1)
        return (db * self.q_int8.to(self.compute_dtype)).reshape(self.out_features, self.in_features)

    def dequant_weight(self) -> torch.Tensor:
        w_q = self._dequant_quantized()
        if self._w_grad_hook is not None and w_q.requires_grad:
            w_q.register_hook(self._w_grad_hook)
        return w_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequant_weight().to(x.dtype))

    @torch.no_grad()
    def refresh_q_int8_(self) -> None:
        if hasattr(self, "gidx"):
            tbl = _get_torch_tables(self.d_orig.device)
            self.q_int8.copy_(_compute_iq_q_int8(TYPE_IQ2_S, self.gidx, self.signs_u8, tbl))

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.5, 2.0)
        self.ls.clamp_(0.0, 15.0)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        n = self.n_blocks
        out = np.empty((n, 82), dtype=np.uint8)
        d_f16 = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16)
        out[:, 0:2] = d_f16.reshape(n, 1).view(np.uint8)
        g = (self.gidx.detach().cpu().numpy() if hasattr(self, "gidx") else self._gidx_cpu).astype(np.uint16)  # (n, 32)
        out[:, 2:34] = (g & 0xFF).astype(np.uint8)
        out[:, 34:66] = (self.signs_u8.detach().cpu().numpy() if hasattr(self, "signs_u8") else self._signs_cpu).astype(np.uint8)
        qh4 = ((g >> 8) & 0x03).astype(np.uint8).reshape(n, 8, 4)
        out[:, 66:74] = qh4[:, :, 0] | (qh4[:, :, 1] << 2) | (qh4[:, :, 2] << 4) | (qh4[:, :, 3] << 6)
        sc = np.rint(np.clip(self.ls.detach().cpu().numpy(), 0.0, 15.0)).astype(np.uint8).reshape(n, 8, 2)
        out[:, 74:82] = (sc[:, :, 0] & 0x0F) | ((sc[:, :, 1] & 0x0F) << 4)
        return out.reshape(-1)


class DifferentiableIQ3SLinear(nn.Module):
    """Fast bit-exact IQ3_S (110 B / 256 w): int8 unit cache + FP16 d + 8x 4-bit ls + optional real-weight T2c lattice."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        train_codes: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 110)
        tbl = _get_torch_tables(device)

        b_t = torch.from_numpy(blocks_u8).to(device=device)
        d_t = _fp16_le(b_t[:, :2]).reshape(n_blocks)
        qs = b_t[:, 2:66].to(torch.int32)
        qh = b_t[:, 66:74].to(torch.int32)
        qh_sh = ((qh.unsqueeze(-1) >> tbl["s07"].reshape(1, 1, 8)) & 1).reshape(n_blocks, 64)
        gidx = (qs | (qh_sh << 8)).to(torch.int16).contiguous()
        signs_u8 = b_t[:, 74:106].contiguous()
        sc_b = b_t[:, 106:110].to(torch.int32)
        ls_init = ((sc_b.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n_blocks, 8).float()
        q_int8 = _compute_iq_q_int8(TYPE_IQ3_S, gidx, signs_u8, tbl)

        self.qtype_id = TYPE_IQ3_S
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.train_codes = train_codes
        self.compute_dtype = compute_dtype

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_int8", q_int8)
        if train_codes:
            self.register_buffer("gidx", gidx)
            self.register_buffer("signs_u8", signs_u8)
            self._gidx_cpu: Optional[np.ndarray] = None
            self._signs_cpu: Optional[np.ndarray] = None
        else:
            # Free 6.25 GB of GPU buffers on fixed-code IQ3_S layers; keep compact CPU copy for export
            self._gidx_cpu = gidx.cpu().numpy()
            self._signs_cpu = signs_u8.cpu().numpy()
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.ls = nn.Parameter(ls_init)
        self._w_grad_hook: Optional[Any] = None

    def _dequant_quantized(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult)
        sc_eff = _ste_round_clamp(self.ls, 0.0, 15.0)
        db = (d_eff[:, None] * (1.0 + 2.0 * sc_eff)).to(self.compute_dtype).reshape(self.n_blocks, 8, 1, 1)
        return (db * self.q_int8.to(self.compute_dtype)).reshape(self.out_features, self.in_features)

    def dequant_weight(self) -> torch.Tensor:
        w_q = self._dequant_quantized()
        if self._w_grad_hook is not None and w_q.requires_grad:
            w_q.register_hook(self._w_grad_hook)
        return w_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequant_weight().to(x.dtype))

    @torch.no_grad()
    def refresh_q_int8_(self) -> None:
        if hasattr(self, "gidx"):
            tbl = _get_torch_tables(self.d_orig.device)
            self.q_int8.copy_(_compute_iq_q_int8(TYPE_IQ3_S, self.gidx, self.signs_u8, tbl))

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.5, 2.0)
        self.ls.clamp_(0.0, 15.0)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        n = self.n_blocks
        out = np.empty((n, 110), dtype=np.uint8)
        d_f16 = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16)
        out[:, 0:2] = d_f16.reshape(n, 1).view(np.uint8)
        g = (self.gidx.detach().cpu().numpy() if hasattr(self, "gidx") else self._gidx_cpu).astype(np.uint16)  # (n, 64)
        out[:, 2:66] = (g & 0xFF).astype(np.uint8)
        qh8 = ((g >> 8) & 1).astype(np.uint8).reshape(n, 8, 8)
        shifts = np.arange(8, dtype=np.uint8).reshape(1, 1, 8)
        out[:, 66:74] = (qh8 << shifts).sum(axis=-1).astype(np.uint8)
        out[:, 74:106] = (self.signs_u8.detach().cpu().numpy() if hasattr(self, "signs_u8") else self._signs_cpu).astype(np.uint8)
        sc = np.rint(np.clip(self.ls.detach().cpu().numpy(), 0.0, 15.0)).astype(np.uint8).reshape(n, 4, 2)
        out[:, 106:110] = (sc[:, :, 0] & 0x0F) | ((sc[:, :, 1] & 0x0F) << 4)
        return out.reshape(-1)


class DifferentiableIQ3XXSLinear(nn.Module):
    """Fast bit-exact IQ3_XXS (98 B / 256 w): int8 unit cache (zero gathers!) + FP16 d + 8x 4-bit scales."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 98)
        tbl = _get_torch_tables(device)

        b_t = torch.from_numpy(blocks_u8).to(device=device)
        d_t = _fp16_le(b_t[:, :2]).reshape(n_blocks)
        gidx = b_t[:, 2:66].contiguous()  # (N, 64) uint8
        sc32 = _u32_le(b_t[:, 66:98])     # (N, 8) int64
        ls_init = (sc32 >> 28).float()
        sidx = ((sc32.unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).to(torch.uint8).contiguous()
        q_int8 = _compute_iq_q_int8(TYPE_IQ3_XXS, gidx, sidx, tbl)

        self.qtype_id = TYPE_IQ3_XXS
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_int8", q_int8)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.ls = nn.Parameter(ls_init)

    def dequant_weight(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult)
        sc_eff = _ste_round_clamp(self.ls, 0.0, 15.0)
        db = (d_eff[:, None] * (0.5 + sc_eff) * 0.5).to(self.compute_dtype).reshape(self.n_blocks, 8, 1, 1)
        return (db * self.q_int8.to(self.compute_dtype)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequant_weight().to(x.dtype))

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.5, 2.0)
        self.ls.clamp_(-0.49, 15.49)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        n = self.n_blocks
        out = self._raw_blocks_cpu.copy()
        d_f16 = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16)
        out[:, 0:2] = d_f16.reshape(n, 1).view(np.uint8)
        sc32 = np.ascontiguousarray(out[:, 66:98]).view(np.uint32).reshape(n, 8).copy()
        ls_u32 = np.rint(np.clip(self.ls.detach().cpu().numpy(), 0.0, 15.0)).astype(np.uint32)
        sc32 = (sc32 & np.uint32(0x0FFFFFFF)) | (ls_u32 << np.uint32(28))
        out[:, 66:98] = sc32.view(np.uint8).reshape(n, 32)
        return out.reshape(-1)


class DifferentiableIQ2XXSLinear(nn.Module):
    """Fast bit-exact IQ2_XXS (66 B / 256 w): int8 unit cache + FP16 d + 8x 4-bit ls + real-weight parity lattice."""

    def __init__(
        self,
        raw_bytes: np.ndarray,
        out_features: int,
        in_features: int,
        device: torch.device,
        train_codes: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0
        n_blocks = out_features * (in_features // 256)
        blocks_u8 = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, 66)
        tbl = _get_torch_tables(device)

        b_t = torch.from_numpy(blocks_u8).to(device=device)
        d_t = _fp16_le(b_t[:, :2]).reshape(n_blocks)
        qs32 = _u32_le(b_t[:, 2:66]).reshape(n_blocks, 8, 2)
        ls_init = (qs32[..., 1] >> 28).float()
        sidx = ((qs32[..., 1].unsqueeze(-1) >> tbl["s071421"].reshape(1, 1, 4)) & 0x7F).to(torch.uint8).contiguous()
        gidx = b_t[:, 2:66].reshape(n_blocks, 8, 8)[:, :, :4].contiguous()
        q_int8 = _compute_iq_q_int8(TYPE_IQ2_XXS, gidx, sidx, tbl)

        self.qtype_id = TYPE_IQ2_XXS
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.train_codes = train_codes
        self.compute_dtype = compute_dtype

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_int8", q_int8)
        self.register_buffer("gidx", gidx)
        self.register_buffer("sidx", sidx)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.ls = nn.Parameter(ls_init)
        self._w_grad_hook: Optional[Any] = None

    def _dequant_quantized(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult)
        sc_eff = _ste_round_clamp(self.ls, 0.0, 15.0)
        db = (d_eff[:, None] * (0.5 + sc_eff) * 0.25).to(self.compute_dtype).reshape(self.n_blocks, 8, 1, 1)
        return (db * self.q_int8.to(self.compute_dtype)).reshape(self.out_features, self.in_features)

    def dequant_weight(self) -> torch.Tensor:
        w_q = self._dequant_quantized()
        if self._w_grad_hook is not None and w_q.requires_grad:
            w_q.register_hook(self._w_grad_hook)
        return w_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequant_weight().to(x.dtype))

    @torch.no_grad()
    def refresh_q_int8_(self) -> None:
        tbl = _get_torch_tables(self.d_orig.device)
        self.q_int8.copy_(_compute_iq_q_int8(TYPE_IQ2_XXS, self.gidx, self.sidx, tbl))

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.5, 2.0)
        self.ls.clamp_(0.0, 15.0)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        n = self.n_blocks
        out = np.empty((n, 66), dtype=np.uint8)
        d_f16 = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16)
        out[:, 0:2] = d_f16.reshape(n, 1).view(np.uint8)
        g = self.gidx.detach().cpu().numpy().astype(np.uint8)        # (n, 8, 4)
        s = self.sidx.detach().cpu().numpy().astype(np.uint32)       # (n, 8, 4)
        ls_u32 = np.rint(np.clip(self.ls.detach().cpu().numpy(), 0.0, 15.0)).astype(np.uint32)  # (n, 8)
        hi_u32 = (s[:, :, 0] | (s[:, :, 1] << 7) | (s[:, :, 2] << 14) | (s[:, :, 3] << 21) | (ls_u32 << 28))
        qs_bytes = np.empty((n, 8, 8), dtype=np.uint8)
        qs_bytes[:, :, 0:4] = g
        qs_bytes[:, :, 4:8] = hi_u32.reshape(n, 8, 1).view(np.uint8)
        out[:, 2:66] = qs_bytes.reshape(n, 64)
        return out.reshape(-1)


class DifferentiableIQ4XSLinear(nn.Module):
    """Fast bit-exact IQ4_XS (136 B / 256 w): int8 KVALUES_IQ4NL cache + FP16 d + 8x 6-bit signed ls in [-32..31]."""

    def __init__(
        self,
        raw_bytes: np.ndarray | bytes,
        out_features: int,
        in_features: int,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert in_features % 256 == 0, f"in_features={in_features} not divisible by 256"
        n_blocks = out_features * (in_features // 256)
        raw_arr = (
            np.frombuffer(raw_bytes, dtype=np.uint8)
            if isinstance(raw_bytes, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(raw_bytes, dtype=np.uint8)
        )
        blocks_u8 = np.ascontiguousarray(raw_arr, dtype=np.uint8).reshape(n_blocks, 136)
        tbl = _get_torch_tables(device)

        b_t = torch.from_numpy(blocks_u8).to(device=device)
        d_t = _fp16_le(b_t[:, :2]).reshape(n_blocks)
        sh = _u16_le(b_t[:, 2:4])  # (n_blocks, 1)
        sl = b_t[:, 4:8].to(torch.int32)
        sl_nib = ((sl.unsqueeze(-1) >> tbl["s04"].reshape(1, 1, 2)) & 0x0F).reshape(n_blocks, 8)
        sh_2 = (sh >> tbl["s_iq4_h"].reshape(1, 8)) & 0x03
        ls_init = ((sl_nib | (sh_2 << 4)) - 32).float()
        qs = (
            (b_t[:, 8:136].to(torch.int32).reshape(n_blocks, 8, 1, 16) >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F
        ).reshape(n_blocks, 8, 1, 32).long()
        q_int8 = tbl["kvalues_iq4nl"][qs].to(torch.int8).contiguous()

        self.qtype_id = TYPE_IQ4_XS
        self.out_features = out_features
        self.in_features = in_features
        self.n_blocks = n_blocks
        self.compute_dtype = compute_dtype
        self._raw_blocks_cpu = blocks_u8.copy()

        self.register_buffer("d_orig", d_t)
        self.register_buffer("q_int8", q_int8)
        self.d_mult = nn.Parameter(torch.ones(n_blocks, device=device, dtype=torch.float32))
        self.ls = nn.Parameter(ls_init)

    def dequant_weight(self) -> torch.Tensor:
        d_eff = _ste_fp16(self.d_orig * self.d_mult)
        sc_eff = _ste_round_clamp(self.ls, -32.0, 31.0)
        dl = (d_eff[:, None] * sc_eff).to(self.compute_dtype).reshape(self.n_blocks, 8, 1, 1)
        return (dl * self.q_int8.to(self.compute_dtype)).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequant_weight().to(x.dtype))

    @torch.no_grad()
    def clamp_ste_params_(self) -> None:
        self.d_mult.clamp_(0.5, 2.0)
        self.ls.clamp_(-32.49, 31.49)

    @torch.no_grad()
    def export_raw_bytes(self) -> np.ndarray:
        n = self.n_blocks
        out = self._raw_blocks_cpu.copy()
        d_f16 = (self.d_orig * self.d_mult).detach().cpu().numpy().astype(np.float16)
        out[:, 0:2] = d_f16.reshape(n, 1).view(np.uint8)
        u = np.clip(np.rint(self.ls.detach().cpu().numpy()).astype(np.int32) + 32, 0, 63).astype(np.uint16)
        sl = (u & 0x0F).astype(np.uint8).reshape(n, 4, 2)
        sh = ((u >> 4) & 0x03).astype(np.uint16)
        shifts = np.arange(8, dtype=np.uint16).reshape(1, 8) * 2
        scales_h = (sh << shifts).sum(axis=-1, dtype=np.uint16)
        out[:, 2:4] = scales_h.reshape(n, 1).view(np.uint8)
        out[:, 4:8] = sl[:, :, 0] | (sl[:, :, 1] << 4)
        return out.reshape(-1)

    @torch.no_grad()
    def export_packed_bytes(self) -> bytes:
        return self.export_raw_bytes().tobytes()


# ---------------------------------------------------------------------------
# Polyak-Budgeted Efficiency-Ranked Discrete Sweeps (T2b Sub-Scales + T2c Lattice)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_subscale_polyak_candidates(
    mod: nn.Module,
    g_ls: torch.Tensor,
    max_frac: float = 0.015,
) -> Optional[Dict[str, torch.Tensor]]:
    """Collect top efficiency-ranked sub-scale (+/-1) candidates for Polyak-budgeted descent."""
    is_iq4 = (mod.qtype_id == TYPE_IQ4_XS)
    lo_ls, hi_ls = (-32.0, 31.0) if is_iq4 else (0.0, 15.0)
    d_q = (mod.d_orig * mod.d_mult).detach().to(torch.float16).float()
    ls_cur = mod.ls.detach().clamp(lo_ls, hi_ls).round()
    g_f = g_ls.float()
    ls_cand = (ls_cur - torch.sign(g_f)).clamp(lo_ls, hi_ls)
    dls = ls_cand - ls_cur
    gain = -g_f * dls  # exact first-order loss drop > 0
    if mod.qtype_id == TYPE_IQ3_S:
        step_coeff = 2.0
    elif is_iq4:
        step_coeff = 1.0
    elif mod.qtype_id == TYPE_IQ3_XXS:
        step_coeff = 0.5
    else:
        step_coeff = 0.25
    q_norm2 = mod.q_int8.float().square().sum(dim=(-2, -1))
    dw2 = (d_q[:, None] * step_coeff).square() * q_norm2
    valid = (dls != 0.0) & (gain > 0.0) & (dw2 > 1e-18)
    n_val = int(valid.sum().item())
    if n_val == 0:
        return None
    flat_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
    eff = gain.reshape(-1)[flat_idx] / dw2.reshape(-1)[flat_idx]
    gn = gain.reshape(-1)[flat_idx]
    nv = ls_cand.reshape(-1)[flat_idx].to(torch.int8 if is_iq4 else torch.uint8)
    k_cap = max(32, int(mod.ls.numel() * max_frac))
    if n_val > k_cap:
        top_e, top_i = torch.topk(eff, k=k_cap)
        flat_idx, eff, gn, nv = flat_idx[top_i], top_e, gn[top_i], nv[top_i]
    return {
        "flat_idx": flat_idx.to(torch.int32).cpu(),
        "new_ls": nv.cpu(),
        "eff": eff.float().cpu(),
        "gain": gn.float().cpu(),
    }


@torch.no_grad()
def apply_subscale_polyak_candidates(
    mod: nn.Module,
    cand: Dict[str, torch.Tensor],
    thr: float,
) -> Tuple[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Apply accepted sub-scale flips (eff >= thr) and return rollback tuple (flat_idx, old_vals)."""
    keep = cand["eff"] >= thr
    n_fl = int(keep.sum().item())
    if n_fl == 0:
        return 0, None
    dev = mod.ls.device
    fi = cand["flat_idx"][keep].to(device=dev, dtype=torch.long)
    nv = cand["new_ls"][keep].to(device=dev, dtype=mod.ls.dtype)
    ls_flat = mod.ls.reshape(-1)
    old_vals = ls_flat[fi].clone()
    ls_flat[fi] = nv
    return n_fl, (fi.cpu(), old_vals.cpu())


@torch.no_grad()
def rollback_subscale_flips(mod: nn.Module, rb: Tuple[torch.Tensor, torch.Tensor]) -> None:
    fi, old_vals = rb
    dev = mod.ls.device
    mod.ls.reshape(-1)[fi.to(device=dev, dtype=torch.long)] = old_vals.to(device=dev, dtype=mod.ls.dtype)


@torch.no_grad()
def collect_lattice_polyak_candidates(
    mod: nn.Module,
    g_w: torch.Tensor,
    eta_probe: float,
    max_frac: float = 0.006,
    chunk_blocks: int = 16_384,
) -> Optional[Dict[str, torch.Tensor]]:
    """Chunked exact Theorem 2c / parity-exact candidate discovery + efficiency ranking (<1 MB/layer output)."""
    qid = mod.qtype_id
    assert qid in (TYPE_IQ2_S, TYPE_IQ3_S, TYPE_IQ2_XXS)
    device = mod.d_orig.device
    tbl = _get_torch_tables(device)
    d_q = (mod.d_orig * mod.d_mult).detach().to(torch.float16).float()
    ls_q = mod.ls.detach().clamp(0.0, 15.0).round()
    n_blocks = mod.n_blocks

    if qid == TYPE_IQ3_S:
        db_all = (d_q[:, None] * (1.0 + 2.0 * ls_q)).reshape(n_blocks, 8, 1, 1)
        tuples_per_blk = 64
        tup_dim = 4
    elif qid == TYPE_IQ2_S:
        db_all = (d_q[:, None] * (0.5 + ls_q) * 0.25).reshape(n_blocks, 16, 1, 1)
        tuples_per_blk = 32
        tup_dim = 8
    else:
        db_all = (d_q[:, None] * (0.5 + ls_q) * 0.25).reshape(n_blocks, 8, 1, 1)
        tuples_per_blk = 32
        tup_dim = 8

    g_blocks = g_w.reshape(n_blocks, *mod.q_int8.shape[1:])
    k_cap = max(32, int(n_blocks * tuples_per_blk * max_frac))

    parts_fi: List[torch.Tensor] = []
    parts_ng: List[torch.Tensor] = []
    parts_ns: List[torch.Tensor] = []
    parts_eff: List[torch.Tensor] = []
    parts_gn: List[torch.Tensor] = []

    for s in range(0, n_blocks, chunk_blocks):
        e = min(n_blocks, s + chunk_blocks)
        m = e - s
        db = db_all[s:e]
        q_old = mod.q_int8[s:e].float()
        w_cur = db * q_old
        g_ch = g_blocks[s:e].float()
        w_tgt = w_cur - eta_probe * g_ch
        db_abs = db.abs().clamp_min(1e-12)
        db_sign = torch.where(db >= 0.0, 1.0, -1.0)
        if qid == TYPE_IQ3_S:
            t_shape = (m, 64, 4)
            q_tgt = ((w_tgt * db_sign) / db_abs).reshape(t_shape)
            ng, ns_bytes, _ = project_unconstrained_lattice_torch(q_tgt, mod.gidx[s:e], mod.signs_u8[s:e], TYPE_IQ3_S, hysteresis=1.0, chunk_blocks=chunk_blocks)
            q_new = _compute_iq_q_int8(TYPE_IQ3_S, ng, ns_bytes, tbl, chunk_blocks=chunk_blocks).float()
            # Unpack ns_bytes (m, 32) into per-tuple 4-bit nibbles (m, 64) for race-free sparse updates!
            ns_per_tup = torch.stack((ns_bytes & 0x0F, (ns_bytes >> 4) & 0x0F), dim=-1).reshape(m, 64).to(torch.uint8)
            valid_db = (db.abs() > 1e-12).expand(m, 8, 8, 1).reshape(m, 64)
        elif qid == TYPE_IQ2_S:
            t_shape = (m, 32, 8)
            q_tgt = ((w_tgt * db_sign) / db_abs).reshape(t_shape)
            ng, ns_per_tup, _ = project_unconstrained_lattice_torch(q_tgt, mod.gidx[s:e], mod.signs_u8[s:e], TYPE_IQ2_S, hysteresis=1.0, chunk_blocks=chunk_blocks)
            q_new = _compute_iq_q_int8(TYPE_IQ2_S, ng, ns_per_tup, tbl, chunk_blocks=chunk_blocks).float()
            valid_db = (db.abs() > 1e-12).expand(m, 16, 2, 1).reshape(m, 32)
        else:
            t_shape = (m, 8, 4, 8)
            q_tgt = ((w_tgt * db_sign) / db_abs).reshape(t_shape)
            ng, ns_per_tup, _ = project_iq2_xxs_lattice_torch(q_tgt, mod.gidx[s:e], mod.sidx[s:e], hysteresis=1.0, chunk_blocks=min(chunk_blocks, 1024))
            q_new = _compute_iq_q_int8(TYPE_IQ2_XXS, ng, ns_per_tup, tbl, chunk_blocks=chunk_blocks).float()
            valid_db = (db.abs() > 1e-12).expand(m, 8, 4, 1).reshape(m, 8, 4)

        dw = (db * (q_new - q_old)).reshape(-1, tup_dim)
        g_t = g_ch.reshape(-1, tup_dim)
        gain = -(g_t * dw).sum(dim=-1)
        dw2 = dw.square().sum(dim=-1)
        valid = valid_db.reshape(-1) & (gain > 0.0) & (dw2 > 1e-18)
        n_val = int(valid.sum().item())
        if n_val == 0:
            continue
        loc_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
        eff = gain[loc_idx] / dw2[loc_idx]
        gn = gain[loc_idx]
        ng_v = ng.reshape(-1)[loc_idx]
        ns_v = ns_per_tup.reshape(-1)[loc_idx]
        ch_cap = max(32, int(m * tuples_per_blk * max_frac))
        if n_val > ch_cap:
            top_e, top_i = torch.topk(eff, k=ch_cap)
            loc_idx, eff, gn, ng_v, ns_v = loc_idx[top_i], top_e, gn[top_i], ng_v[top_i], ns_v[top_i]
        parts_fi.append((loc_idx + s * tuples_per_blk).to(torch.int32).cpu())
        parts_ng.append(ng_v.to(torch.int16).cpu())
        parts_ns.append(ns_v.to(torch.uint8).cpu())
        parts_eff.append(eff.float().cpu())
        parts_gn.append(gn.float().cpu())

    if not parts_fi:
        return None
    fi = torch.cat(parts_fi)
    ng_all = torch.cat(parts_ng)
    ns_all = torch.cat(parts_ns)
    eff_all = torch.cat(parts_eff)
    gn_all = torch.cat(parts_gn)
    if fi.numel() > k_cap:
        top_e, top_i = torch.topk(eff_all, k=k_cap)
        fi, ng_all, ns_all, eff_all, gn_all = fi[top_i], ng_all[top_i], ns_all[top_i], top_e, gn_all[top_i]
    return {"flat_idx": fi, "ng": ng_all, "ns": ns_all, "eff": eff_all, "gain": gn_all}


@torch.no_grad()
def apply_lattice_polyak_candidates(
    mod: nn.Module,
    cand: Dict[str, torch.Tensor],
    thr: float,
) -> Tuple[int, Optional[Dict[str, torch.Tensor]]]:
    """Apply accepted lattice flips (eff >= thr), refresh int8 cache, and return compact rollback dict."""
    keep = cand["eff"] >= thr
    n_fl = int(keep.sum().item())
    if n_fl == 0:
        return 0, None
    dev = mod.d_orig.device
    fi = cand["flat_idx"][keep].to(device=dev, dtype=torch.long)
    ng_v = cand["ng"][keep].to(device=dev, dtype=mod.gidx.dtype)
    ns_v = cand["ns"][keep].to(device=dev, dtype=torch.uint8)

    g_flat = mod.gidx.reshape(-1)
    old_g = g_flat[fi].clone()
    g_flat[fi] = ng_v

    if mod.qtype_id == TYPE_IQ2_S:
        s_flat = mod.signs_u8.reshape(-1)
        old_s = s_flat[fi].clone()
        s_flat[fi] = ns_v
    elif mod.qtype_id == TYPE_IQ3_S:
        # Race-free per-tuple 4-bit nibble update!
        nib = torch.stack((mod.signs_u8 & 0x0F, (mod.signs_u8 >> 4) & 0x0F), dim=-1).reshape(-1)
        old_s = nib[fi].clone()
        nib[fi] = ns_v
        nib2 = nib.reshape(mod.n_blocks, 32, 2)
        mod.signs_u8.copy_((nib2[..., 0] | (nib2[..., 1] << 4)).to(torch.uint8))
    else:
        s_flat = mod.sidx.reshape(-1)
        old_s = s_flat[fi].clone()
        s_flat[fi] = ns_v

    mod.refresh_q_int8_()
    return n_fl, {"flat_idx": fi.cpu(), "old_g": old_g.cpu(), "old_s": old_s.cpu()}


@torch.no_grad()
def rollback_lattice_flips(mod: nn.Module, rb: Dict[str, torch.Tensor]) -> None:
    dev = mod.d_orig.device
    fi = rb["flat_idx"].to(device=dev, dtype=torch.long)
    mod.gidx.reshape(-1)[fi] = rb["old_g"].to(device=dev, dtype=mod.gidx.dtype)
    old_s = rb["old_s"].to(device=dev, dtype=torch.uint8)
    if mod.qtype_id == TYPE_IQ2_S:
        mod.signs_u8.reshape(-1)[fi] = old_s
    elif mod.qtype_id == TYPE_IQ3_S:
        nib = torch.stack((mod.signs_u8 & 0x0F, (mod.signs_u8 >> 4) & 0x0F), dim=-1).reshape(-1)
        nib[fi] = old_s
        nib2 = nib.reshape(mod.n_blocks, 32, 2)
        mod.signs_u8.copy_((nib2[..., 0] | (nib2[..., 1] << 4)).to(torch.uint8))
    else:
        mod.sidx.reshape(-1)[fi] = old_s
    mod.refresh_q_int8_()


@torch.no_grad()
def global_polyak_threshold(
    cands_map: Mapping[str, Dict[str, torch.Tensor]],
    loss_budget: float,
) -> Tuple[Optional[float], int, float]:
    """Find exact global efficiency threshold `thr` such that sum_{eff >= thr} gain <= loss_budget."""
    if not cands_map or loss_budget <= 0.0:
        return None, 0, 0.0
    all_eff = torch.cat([c["eff"] for c in cands_map.values()])
    all_gn = torch.cat([c["gain"] for c in cands_map.values()])
    if all_eff.numel() == 0:
        return None, 0, 0.0
    order = torch.argsort(all_eff, descending=True)
    csum = torch.cumsum(all_gn[order].double(), dim=0)
    n_take = int((csum <= loss_budget).sum().item())
    if n_take == 0:
        if float(all_gn[order[0]].item()) <= 1.5 * loss_budget:
            n_take = 1
        else:
            return None, 0, 0.0
    thr = float(all_eff[order[n_take - 1]].item())
    exp_gain = float(csum[n_take - 1].item())
    return thr, n_take, exp_gain


def patch_gguf_inplace(
    src_gguf: Path,
    dst_gguf: Path,
    patched_tensors: Mapping[str, np.ndarray],
) -> Dict[str, object]:
    """Copy src_gguf -> dst_gguf and overwrite exact byte slices (0-byte size diff, handles Q2_0=42)."""
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gguf, dst_gguf)

    _, tensor_index = read_gguf_index(src_gguf)

    n_written = 0
    total_bytes = 0
    changed_bytes = 0
    with open(dst_gguf, "r+b") as f:
        for name, arr in patched_tensors.items():
            if name not in tensor_index:
                raise KeyError(f"GGUF tensor not found: {name}")
            info = tensor_index[name]
            new_bytes = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            if new_bytes.nbytes != info.n_bytes:
                raise ValueError(f"{name}: byte size mismatch {new_bytes.nbytes} != {info.n_bytes}")
            f.seek(info.data_offset)
            old_bytes = np.frombuffer(f.read(info.n_bytes), dtype=np.uint8)
            changed_bytes += int(np.count_nonzero(old_bytes != new_bytes))
            total_bytes += info.n_bytes
            f.seek(info.data_offset)
            f.write(new_bytes.tobytes())
            n_written += 1

    assert src_gguf.stat().st_size == dst_gguf.stat().st_size, "GGUF size changed!"
    return {
        "src_bytes": src_gguf.stat().st_size,
        "dst_bytes": dst_gguf.stat().st_size,
        "tensors_patched": n_written,
        "patched_total_bytes": total_bytes,
        "changed_bytes": changed_bytes,
        "changed_bytes_pct": round(100.0 * changed_bytes / max(1, total_bytes), 4),
    }
