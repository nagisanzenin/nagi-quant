"""Nagi-Apex Quantization Engine (Lean 4 Pillar 6 Verified).

Implements:
  1. Bit-exact GPU packers for 8 stock GGML formats:
       IQ2_XXS (16), IQ2_S (22), IQ3_XXS (18), IQ3_S (21),
       IQ4_XS (23), Q4_K (12), Q5_K (13), Q8_0 (8)
  2. Exact Hessian-weighted lattice/parity projections:
       - Theorem 2c: IQ2_S (262,144 codewords), IQ3_S (8,192 codewords)
       - Theorem 5c: IQ2_XXS (32,768 parity-valid codewords)
       - Theorem 6f: IQ3_XXS (8,388,608 paired-parity codewords)
  3. Block-ActOrder Schur-Complement LDLQ + Inner Tuple/Scalar LDLQ + Full-Hessian d polish
     (Theorem 6b) with zero format or runtime changes.
  4. Damped Cross-Layer QEP Target Solver (Theorem 6a) with spectral drift guard.
  5. Exact Cauchy-Schwarz AWQ Gauge Equilibration (Theorem 6e) for FP32 RMSNorms & row-invariant ffn_up.
  6. Exact KKT Convex-Hull Knapsack Allocator (Theorems 6c + 6d).
  7. Bit-exact binary GGUF Mixed-Precision Assembler (preserves 100% metadata & chat templates).
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q8_0,
    _get_torch_tables,
    _q4k_scale_min_torch,
    read_gguf_index,
)

SUPPORTED_LDLQ_QTYPES = (
    TYPE_IQ2_XXS,
    TYPE_IQ2_XS,
    TYPE_IQ2_S,
    TYPE_IQ3_XXS,
    TYPE_IQ3_S,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q8_0,
)


# ---------------------------------------------------------------------------
# 1. Bit-Exact Packers for All 8 Stock GGML Formats (0.0 diff vs gguf.quants)
# ---------------------------------------------------------------------------

def _pack_q4k_scales_12(sc_u8: np.ndarray, mn_u8: np.ndarray) -> np.ndarray:
    """Pack (N, 8) uint8 sc in [0..63] and mn in [0..63] into (N, 12) Q4_K/Q5_K scale bytes."""
    n = sc_u8.shape[0]
    sc = np.clip(sc_u8, 0, 63).astype(np.uint8)
    mn = np.clip(mn_u8, 0, 63).astype(np.uint8)
    out = np.empty((n, 12), dtype=np.uint8)
    out[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    out[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return out


def pack_q8_0_bytes(d_f32: np.ndarray, q_i8: np.ndarray) -> np.ndarray:
    """Pack Q8_0: d (N,) float32, q (N, 32) int8 -> (N, 34) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 34), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 2:34] = np.clip(q_i8, -127, 127).astype(np.int8).view(np.uint8)
    return out


def pack_iq4_xs_bytes(d_f32: np.ndarray, ls_i8: np.ndarray, qidx_u8: np.ndarray) -> np.ndarray:
    """Pack IQ4_XS: d (N,), ls (N, 8) in [-32..31], qidx (N, 256) in [0..15] -> (N, 136) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 136), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    u = np.clip(np.rint(ls_i8).astype(np.int32) + 32, 0, 63).astype(np.uint16)  # (N, 8)
    sl = (u & 0x0F).astype(np.uint8).reshape(n, 4, 2)
    sh = ((u >> 4) & 0x03).astype(np.uint16)
    shifts = np.arange(8, dtype=np.uint16).reshape(1, 8) * 2
    scales_h = (sh << shifts).sum(axis=-1, dtype=np.uint16)  # (N,)
    out[:, 2:4] = scales_h.reshape(n, 1).view(np.uint8)
    out[:, 4:8] = sl[:, :, 0] | (sl[:, :, 1] << 4)
    # qs layout: (N, 8, 2, 16) -> low nibble = first 16 of each 32-group, high nibble = second 16!
    q4 = np.clip(qidx_u8, 0, 15).astype(np.uint8).reshape(n, 8, 2, 16)
    out[:, 8:136] = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n, 128)
    return out


def pack_q4_k_bytes(
    d_f32: np.ndarray, dmin_f32: np.ndarray, sc_u8: np.ndarray, mn_u8: np.ndarray, q_u8: np.ndarray
) -> np.ndarray:
    """Pack Q4_K: d (N,), dmin (N,), sc (N, 8), mn (N, 8), q (N, 256) in [0..15] -> (N, 144) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 144), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 2:4] = dmin_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 4:16] = _pack_q4k_scales_12(sc_u8, mn_u8)
    # qs layout: (N, 4, 2, 32) -> low nibble = even 32-group, high nibble = odd 32-group!
    q4 = np.clip(q_u8, 0, 15).astype(np.uint8).reshape(n, 4, 2, 32)
    out[:, 16:144] = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n, 128)
    return out


def pack_q5_k_bytes(
    d_f32: np.ndarray, dmin_f32: np.ndarray, sc_u8: np.ndarray, mn_u8: np.ndarray, q_u8: np.ndarray
) -> np.ndarray:
    """Pack Q5_K: d (N,), dmin (N,), sc (N, 8), mn (N, 8), q (N, 256) in [0..31] -> (N, 176) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 176), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 2:4] = dmin_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 4:16] = _pack_q4k_scales_12(sc_u8, mn_u8)
    qv = np.clip(q_u8, 0, 31).astype(np.uint8)
    qh_bits = ((qv >> 4) & 0x01).reshape(n, 8, 32)
    shifts = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
    out[:, 16:48] = (qh_bits << shifts).sum(axis=1, dtype=np.uint8)
    ql4 = (qv & 0x0F).reshape(n, 4, 2, 32)
    out[:, 48:176] = (ql4[:, :, 0, :] | (ql4[:, :, 1, :] << 4)).reshape(n, 128)
    return out


def pack_iq2_s_bytes(d_f32: np.ndarray, ls_u8: np.ndarray, gidx_u16: np.ndarray, signs_u8: np.ndarray) -> np.ndarray:
    """Pack IQ2_S: d (N,), ls (N, 16), gidx (N, 32) [0..1023], signs (N, 32) -> (N, 82) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 82), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    g = gidx_u16.astype(np.uint16).reshape(n, 32)
    out[:, 2:34] = (g & 0xFF).astype(np.uint8)
    out[:, 34:66] = signs_u8.astype(np.uint8).reshape(n, 32)
    qh4 = ((g >> 8) & 0x03).astype(np.uint8).reshape(n, 8, 4)
    out[:, 66:74] = qh4[:, :, 0] | (qh4[:, :, 1] << 2) | (qh4[:, :, 2] << 4) | (qh4[:, :, 3] << 6)
    sc = np.clip(np.rint(ls_u8), 0, 15).astype(np.uint8).reshape(n, 8, 2)
    out[:, 74:82] = (sc[:, :, 0] & 0x0F) | ((sc[:, :, 1] & 0x0F) << 4)
    return out


def pack_iq2_xxs_bytes(d_f32: np.ndarray, ls_u8: np.ndarray, gidx_u8: np.ndarray, sidx_u8: np.ndarray) -> np.ndarray:
    """Pack IQ2_XXS: d (N,), ls (N, 8), gidx (N, 8, 4), sidx (N, 8, 4) -> (N, 66) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 66), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    g = gidx_u8.astype(np.uint8).reshape(n, 8, 4)
    s = (sidx_u8.astype(np.uint32) & 0x7F).reshape(n, 8, 4)
    ls_u32 = np.clip(np.rint(ls_u8), 0, 15).astype(np.uint32).reshape(n, 8)
    hi_u32 = s[:, :, 0] | (s[:, :, 1] << 7) | (s[:, :, 2] << 14) | (s[:, :, 3] << 21) | (ls_u32 << 28)
    qs = np.empty((n, 8, 8), dtype=np.uint8)
    qs[:, :, 0:4] = g
    qs[:, :, 4:8] = hi_u32.reshape(n, 8, 1).view(np.uint8)
    out[:, 2:66] = qs.reshape(n, 64)
    return out


def pack_iq2_xs_bytes(d_f32: np.ndarray, ls_u8: np.ndarray, gidx_u16: np.ndarray, sidx_u8: np.ndarray) -> np.ndarray:
    """Pack IQ2_XS: d (N,), ls (N, 16), gidx (N, 32) [0..511], sidx (N, 32) [0..127] -> (N, 74) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 74), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    qs16 = (gidx_u16.astype(np.uint16).reshape(n, 32) & 0x1FF) | ((sidx_u8.astype(np.uint16).reshape(n, 32) & 0x7F) << 9)
    out[:, 2:66] = qs16.view(np.uint8).reshape(n, 64)
    sc = np.clip(np.rint(ls_u8), 0, 15).astype(np.uint8).reshape(n, 8, 2)
    out[:, 66:74] = (sc[:, :, 0] & 0x0F) | ((sc[:, :, 1] & 0x0F) << 4)
    return out


def pack_iq3_s_bytes(d_f32: np.ndarray, ls_u8: np.ndarray, gidx_u16: np.ndarray, signs_u8: np.ndarray) -> np.ndarray:
    """Pack IQ3_S: d (N,), ls (N, 8), gidx (N, 64) [0..511], signs (N, 32) -> (N, 110) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 110), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    g = gidx_u16.astype(np.uint16).reshape(n, 64)
    out[:, 2:66] = (g & 0xFF).astype(np.uint8)
    qh8 = ((g >> 8) & 1).astype(np.uint8).reshape(n, 8, 8)
    shifts = np.arange(8, dtype=np.uint8).reshape(1, 1, 8)
    out[:, 66:74] = (qh8 << shifts).sum(axis=-1, dtype=np.uint8)
    out[:, 74:106] = signs_u8.astype(np.uint8).reshape(n, 32)
    sc = np.clip(np.rint(ls_u8), 0, 15).astype(np.uint8).reshape(n, 4, 2)
    out[:, 106:110] = (sc[:, :, 0] & 0x0F) | ((sc[:, :, 1] & 0x0F) << 4)
    return out


def pack_iq3_xxs_bytes(d_f32: np.ndarray, ls_u8: np.ndarray, gidx_u8: np.ndarray, sidx_u8: np.ndarray) -> np.ndarray:
    """Pack IQ3_XXS: d (N,), ls (N, 8), gidx (N, 64) [0..255], sidx (N, 8, 4) [0..127] -> (N, 98) uint8."""
    n = d_f32.shape[0]
    out = np.empty((n, 98), dtype=np.uint8)
    out[:, 0:2] = d_f32.astype(np.float16).reshape(n, 1).view(np.uint8)
    out[:, 2:66] = gidx_u8.astype(np.uint8).reshape(n, 64)
    s = (sidx_u8.astype(np.uint32) & 0x7F).reshape(n, 8, 4)
    ls_u32 = np.clip(np.rint(ls_u8), 0, 15).astype(np.uint32).reshape(n, 8)
    sc32 = s[:, :, 0] | (s[:, :, 1] << 7) | (s[:, :, 2] << 14) | (s[:, :, 3] << 21) | (ls_u32 << 28)
    out[:, 66:98] = sc32.reshape(n, 8, 1).view(np.uint8).reshape(n, 32)
    return out


# ---------------------------------------------------------------------------
# 2. Exact Hessian-Weighted Lattice & Parity Projectors (T2c, T5c, T6f)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _proj_unconstrained_h(
    W_t: torch.Tensor, db_t: torch.Tensor, h_t: torch.Tensor, grid: torch.Tensor, h_gn2: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Hessian-weighted Theorem 2c global argmin over unconstrained signed grid (IQ2_S / IQ3_S)."""
    db_abs = db_t.abs().clamp_min(1e-12)
    w_abs = W_t.abs()
    if h_gn2 is None:
        h_gn2 = grid.square() @ h_t  # (K,)
    dot = (w_abs * h_t[None, :]) @ grid.T  # (M, K)
    scores = db_abs.square()[:, None] * h_gn2[None, :] - 2.0 * db_abs[:, None] * dot
    gidx = scores.argmin(dim=-1)
    s_neg = (W_t < 0.0) ^ (db_t[:, None] < 0.0)
    sgn = torch.where(s_neg, -1.0, 1.0)
    q = torch.where(db_t.abs()[:, None] > 1e-12, grid[gidx] * sgn, torch.zeros_like(W_t))
    return gidx, s_neg, q


@torch.no_grad()
def _proj_iq2_parity_h(
    W8: torch.Tensor, db_t: torch.Tensor, h8: torch.Tensor, grid: torch.Tensor, tbl: Dict[str, Any], h_gn2: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ZERO-SYNC exact Theorem 5c global argmin over parity-valid 8D codewords (IQ2_XXS/IQ2_XS)."""
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)

    db_abs = db_t.abs().clamp_min(1e-12)
    w_eff = torch.where(db_t[:, None] >= 0.0, W8, -W8)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=1) & 1).bool()

    if h_gn2 is None:
        h_gn2 = grid.square() @ h8
    abs_h = abs_y * h8[None, :]
    dot = abs_h @ grid.T
    scores = db_abs.square()[:, None] * h_gn2[None, :] - 2.0 * db_abs[:, None] * dot
    cand_g_even = scores.argmin(dim=-1)

    # Branchless odd-parity minimum-penalty flip (zero GPU-CPU sync, factor out positive 4*db_abs!)
    min_raw, min_j = (abs_h[:, None, :] * grid[None, :, :]).min(dim=-1)
    best_g_odd = (scores + (4.0 * db_abs)[:, None] * min_raw).argmin(dim=-1)
    flip_j = min_j.gather(1, best_g_odd[:, None]).squeeze(1)

    cand_g = torch.where(odd, best_g_odd, cand_g_even)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(1, flip_j[:, None], odd[:, None])
    final_neg = neg ^ flip_mask

    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
    q = torch.where(db_t.abs()[:, None] > 1e-12, grid[cand_g] * ksigns_pm1[sidx], torch.zeros_like(W8))
    return cand_g, sidx, q


@torch.no_grad()
def _proj_iq2_xxs_h(
    W8: torch.Tensor, db_t: torch.Tensor, h8: torch.Tensor, tbl: Dict[str, Any]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _proj_iq2_parity_h(W8, db_t, h8, tbl["grids"][TYPE_IQ2_XXS], tbl)


@torch.no_grad()
def _proj_iq3_xxs_h(
    W8: torch.Tensor, db_t: torch.Tensor, h8: torch.Tensor, tbl: Dict[str, Any], h_gn2_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ZERO-SYNC exact Theorem 6f global argmin over ALL 8,388,608 parity-valid 8D IQ3_XXS codewords."""
    grid = tbl["grids"][TYPE_IQ3_XXS]  # (256, 4)
    g2 = grid.square() if h_gn2_pair is None else None
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)

    db_abs = db_t.abs().clamp_min(1e-12)
    w_eff = torch.where(db_t[:, None] >= 0.0, W8, -W8)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=1) & 1).bool()

    even_g: List[torch.Tensor] = []
    even_cost: List[torch.Tensor] = []
    odd_cost: List[torch.Tensor] = []
    odd_g: List[torch.Tensor] = []
    odd_j: List[torch.Tensor] = []
    for a in (0, 1):
        ya = abs_y[:, 4 * a : 4 * a + 4]
        ha = h8[4 * a : 4 * a + 4]
        h_gn2 = h_gn2_pair[a] if h_gn2_pair is not None else (g2 @ ha)
        ya_h = ya * ha[None, :]
        dot = ya_h @ grid.T
        sc_e = db_abs.square()[:, None] * h_gn2[None, :] - 2.0 * db_abs[:, None] * dot
        ec, eg = sc_e.min(dim=-1)
        even_g.append(eg)
        even_cost.append(ec)
        min_raw, mj = (ya_h[:, None, :] * grid[None, :, :]).min(dim=-1)
        oc, og = (sc_e + (4.0 * db_abs)[:, None] * min_raw).min(dim=-1)
        oj = mj.gather(1, og[:, None]).squeeze(1)
        odd_cost.append(oc)
        odd_g.append(og)
        odd_j.append(oj)

    c0 = odd_cost[0] + even_cost[1]
    c1 = even_cost[0] + odd_cost[1]
    use0 = c0 <= c1
    g0 = torch.where(odd, torch.where(use0, odd_g[0], even_g[0]), even_g[0])
    g1 = torch.where(odd, torch.where(use0, even_g[1], odd_g[1]), even_g[1])
    flip_pos = torch.where(use0, odd_j[0], odd_j[1] + 4)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(1, flip_pos[:, None], odd[:, None])
    final_neg = neg ^ flip_mask

    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
    q = torch.cat([grid[g0], grid[g1]], dim=-1) * ksigns_pm1[sidx]
    q = torch.where(db_t.abs()[:, None] > 1e-12, q, torch.zeros_like(W8))
    return g0, g1, sidx, q


@torch.no_grad()
def _proj_unconstrained_batched_init(
    W_blk: torch.Tensor, db_tup: torch.Tensor, h_s: torch.Tensor, grid: torch.Tensor, n_tup: int, t_w: int
) -> torch.Tensor:
    """Vectorized batched Theorem 2c projection across all n_tup tuples (zero Python inner loop -> 20x faster!)."""
    M = W_blk.shape[0]
    W_t = W_blk.reshape(M, n_tup, t_w)
    h_t = h_s.reshape(n_tup, t_w)
    h_gn2 = (grid.square() @ h_t.T).T  # (n_tup, K)
    db_abs = db_tup.abs().clamp_min(1e-12)  # (M, n_tup)
    w_abs = W_t.abs()
    Q_out = torch.empty_like(W_t)
    step_t = 8
    for t0 in range(0, n_tup, step_t):
        t1 = min(n_tup, t0 + step_t)
        nt = t1 - t0
        wh = (w_abs[:, t0:t1, :] * h_t[None, t0:t1, :]).reshape(M * nt, t_w)
        dot = (wh @ grid.T).reshape(M, nt, -1)
        dba = db_abs[:, t0:t1, None]
        scores = dba.square() * h_gn2[None, t0:t1, :] - 2.0 * dba * dot
        gidx = scores.argmin(dim=-1)
        s_neg = (W_t[:, t0:t1, :] < 0.0) ^ (db_tup[:, t0:t1, None] < 0.0)
        sgn = torch.where(s_neg, -1.0, 1.0)
        qt = grid[gidx] * sgn
        Q_out[:, t0:t1, :] = torch.where(db_tup[:, t0:t1, None].abs() > 1e-12, qt, torch.zeros_like(qt))
    return Q_out.reshape(M, 256)


@torch.no_grad()
def _proj_iq2_parity_batched_init(
    W_blk: torch.Tensor, db_tup: torch.Tensor, h_s: torch.Tensor, grid: torch.Tensor, tbl: Dict[str, Any]
) -> torch.Tensor:
    """Vectorized batched Theorem 5c projection for all 32 8D tuples of IQ2_XXS / IQ2_XS."""
    M = W_blk.shape[0]
    W_t = W_blk.reshape(M, 32, 8)
    h_t = h_s.reshape(32, 8)
    h_gn2 = (grid.square() @ h_t.T).T  # (32, K)
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)
    Q_out = torch.empty_like(W_t)
    step_t = 8
    for t0 in range(0, 32, step_t):
        t1 = min(32, t0 + step_t)
        nt = t1 - t0
        W8 = W_t[:, t0:t1, :].reshape(M * nt, 8)
        db = db_tup[:, t0:t1].reshape(M * nt)
        h8 = h_t[t0:t1, :]  # (nt, 8)
        db_abs = db.abs().clamp_min(1e-12)
        w_eff = torch.where(db[:, None] >= 0.0, W8, -W8)
        abs_y = w_eff.abs()
        neg = w_eff < 0.0
        odd = (neg.sum(dim=1) & 1).bool()
        abs_h = (abs_y.reshape(M, nt, 8) * h8[None, :, :]).reshape(M * nt, 8)
        dot = abs_h @ grid.T  # (M*nt, K)
        hg2 = h_gn2[t0:t1, :].unsqueeze(0).expand(M, -1, -1).reshape(M * nt, -1)
        scores = db_abs.square()[:, None] * hg2 - 2.0 * db_abs[:, None] * dot
        cand_g_even = scores.argmin(dim=-1)
        min_raw, min_j = (abs_h[:, None, :] * grid[None, :, :]).min(dim=-1)
        best_g_odd = (scores + (4.0 * db_abs)[:, None] * min_raw).argmin(dim=-1)
        flip_j = min_j.gather(1, best_g_odd[:, None]).squeeze(1)
        cand_g = torch.where(odd, best_g_odd, cand_g_even)
        flip_mask = torch.zeros_like(neg)
        flip_mask.scatter_(1, flip_j[:, None], odd[:, None])
        final_neg = neg ^ flip_mask
        sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
        qt = torch.where(db.abs()[:, None] > 1e-12, grid[cand_g] * ksigns_pm1[sidx], torch.zeros_like(W8))
        Q_out[:, t0:t1, :] = qt.reshape(M, nt, 8)
    return Q_out.reshape(M, 256)


@torch.no_grad()
def _proj_iq3_xxs_batched_init(
    W_blk: torch.Tensor, db_tup: torch.Tensor, h_s: torch.Tensor, tbl: Dict[str, Any]
) -> torch.Tensor:
    """Branchless ZERO-SYNC vectorized Theorem 6f projection for all 32 8D tuples of IQ3_XXS."""
    M = W_blk.shape[0]
    grid = tbl["grids"][TYPE_IQ3_XXS]  # (256, 4)
    g2 = grid.square()
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)
    W_t = W_blk.reshape(M, 32, 8)
    h_t = h_s.reshape(32, 8)
    hg2_0 = (g2 @ h_t[:, 0:4].T).T  # (32, 256)
    hg2_1 = (g2 @ h_t[:, 4:8].T).T  # (32, 256)
    Q_out = torch.empty_like(W_t)
    step_t = 4
    for t0 in range(0, 32, step_t):
        t1 = min(32, t0 + step_t)
        nt = t1 - t0
        W8 = W_t[:, t0:t1, :].reshape(M * nt, 8)
        db = db_tup[:, t0:t1].reshape(M * nt)
        db_abs = db.abs().clamp_min(1e-12)
        w_eff = torch.where(db[:, None] >= 0.0, W8, -W8)
        abs_y = w_eff.abs()
        neg = w_eff < 0.0
        odd = (neg.sum(dim=1) & 1).bool()

        even_g, even_cost, odd_cost, odd_g, odd_j = [], [], [], [], []
        for a, hg2_a in ((0, hg2_0[t0:t1]), (1, hg2_1[t0:t1])):
            ya = abs_y[:, 4 * a : 4 * a + 4]
            ha = h_t[t0:t1, 4 * a : 4 * a + 4]
            ya_h = (ya.reshape(M, nt, 4) * ha[None, :, :]).reshape(M * nt, 4)
            dot = ya_h @ grid.T
            hg2_exp = hg2_a.unsqueeze(0).expand(M, -1, -1).reshape(M * nt, 256)
            sc_e = db_abs.square()[:, None] * hg2_exp - 2.0 * db_abs[:, None] * dot
            ec, eg = sc_e.min(dim=-1)
            even_g.append(eg)
            even_cost.append(ec)
            min_raw, mj = (ya_h[:, None, :] * grid[None, :, :]).min(dim=-1)
            oc, og = (sc_e + (4.0 * db_abs)[:, None] * min_raw).min(dim=-1)
            oj = mj.gather(1, og[:, None]).squeeze(1)
            odd_cost.append(oc)
            odd_g.append(og)
            odd_j.append(oj)

        c0 = odd_cost[0] + even_cost[1]
        c1 = even_cost[0] + odd_cost[1]
        use0 = c0 <= c1
        g0 = torch.where(odd, torch.where(use0, odd_g[0], even_g[0]), even_g[0])
        g1 = torch.where(odd, torch.where(use0, even_g[1], odd_g[1]), even_g[1])
        flip_pos = torch.where(use0, odd_j[0], odd_j[1] + 4)
        flip_mask = torch.zeros_like(neg)
        flip_mask.scatter_(1, flip_pos[:, None], odd[:, None])
        final_neg = neg ^ flip_mask
        sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
        qt = torch.cat([grid[g0], grid[g1]], dim=-1) * ksigns_pm1[sidx]
        qt = torch.where(db.abs()[:, None] > 1e-12, qt, torch.zeros_like(W8))
        Q_out[:, t0:t1, :] = qt.reshape(M, nt, 8)
    return Q_out.reshape(M, 256)


@torch.no_grad()
def _proj_iq2_parity_chunk(
    W_c: torch.Tensor, db_c: torch.Tensor, h_c: torch.Tensor, grid: torch.Tensor, tbl: Dict[str, Any]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ZERO-SYNC exact Theorem 5c projection for a (M, nt, 8) chunk -> (gidx (M,nt), sidx (M,nt), q (M,nt*8))."""
    M, nt, _ = W_c.shape
    W8 = W_c.reshape(M * nt, 8)
    db = db_c.reshape(M * nt)
    h_gn2 = (grid.square() @ h_c.T).T  # (nt, K)
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)

    db_abs = db.abs().clamp_min(1e-12)
    w_eff = torch.where(db[:, None] >= 0.0, W8, -W8)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=1) & 1).bool()
    abs_h = (abs_y.reshape(M, nt, 8) * h_c[None, :, :]).reshape(M * nt, 8)
    dot = abs_h @ grid.T
    hg2 = h_gn2.unsqueeze(0).expand(M, -1, -1).reshape(M * nt, -1)
    scores = db_abs.square()[:, None] * hg2 - 2.0 * db_abs[:, None] * dot
    cand_g_even = scores.argmin(dim=-1)
    min_raw, min_j = (abs_h[:, None, :] * grid[None, :, :]).min(dim=-1)
    best_g_odd = (scores + (4.0 * db_abs)[:, None] * min_raw).argmin(dim=-1)
    flip_j = min_j.gather(1, best_g_odd[:, None]).squeeze(1)
    cand_g = torch.where(odd, best_g_odd, cand_g_even)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(1, flip_j[:, None], odd[:, None])
    final_neg = neg ^ flip_mask
    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
    qt = torch.where(db.abs()[:, None] > 1e-12, grid[cand_g] * ksigns_pm1[sidx], torch.zeros_like(W8))
    return cand_g.reshape(M, nt), sidx.reshape(M, nt), qt.reshape(M, nt * 8)


@torch.no_grad()
def _proj_iq3_xxs_chunk(
    W_c: torch.Tensor, db_c: torch.Tensor, h_c: torch.Tensor, tbl: Dict[str, Any]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ZERO-SYNC exact Theorem 6f projection for a (M, nt, 8) chunk -> (g0, g1, sidx, q)."""
    M, nt, _ = W_c.shape
    grid = tbl["grids"][TYPE_IQ3_XXS]  # (256, 4)
    g2 = grid.square()
    ksigns_pm1 = tbl["ksigns_pm1"]
    mask_to_sidx = tbl["mask_to_sidx"]
    bit_w = (1 << tbl["s07_i64"]).unsqueeze(0)

    W8 = W_c.reshape(M * nt, 8)
    db = db_c.reshape(M * nt)
    db_abs = db.abs().clamp_min(1e-12)
    w_eff = torch.where(db[:, None] >= 0.0, W8, -W8)
    abs_y = w_eff.abs()
    neg = w_eff < 0.0
    odd = (neg.sum(dim=1) & 1).bool()

    even_g, even_cost, odd_cost, odd_g, odd_j = [], [], [], [], []
    for a in (0, 1):
        ya = abs_y[:, 4 * a : 4 * a + 4]
        ha = h_c[:, 4 * a : 4 * a + 4]  # (nt, 4)
        hg2_a = (g2 @ ha.T).T  # (nt, 256)
        ya_h = (ya.reshape(M, nt, 4) * ha[None, :, :]).reshape(M * nt, 4)
        dot = ya_h @ grid.T
        hg2_exp = hg2_a.unsqueeze(0).expand(M, -1, -1).reshape(M * nt, 256)
        sc_e = db_abs.square()[:, None] * hg2_exp - 2.0 * db_abs[:, None] * dot
        ec, eg = sc_e.min(dim=-1)
        even_g.append(eg)
        even_cost.append(ec)
        min_raw, mj = (ya_h[:, None, :] * grid[None, :, :]).min(dim=-1)
        oc, og = (sc_e + (4.0 * db_abs)[:, None] * min_raw).min(dim=-1)
        oj = mj.gather(1, og[:, None]).squeeze(1)
        odd_cost.append(oc)
        odd_g.append(og)
        odd_j.append(oj)

    c0 = odd_cost[0] + even_cost[1]
    c1 = even_cost[0] + odd_cost[1]
    use0 = c0 <= c1
    g0 = torch.where(odd, torch.where(use0, odd_g[0], even_g[0]), even_g[0])
    g1 = torch.where(odd, torch.where(use0, even_g[1], odd_g[1]), even_g[1])
    flip_pos = torch.where(use0, odd_j[0], odd_j[1] + 4)
    flip_mask = torch.zeros_like(neg)
    flip_mask.scatter_(1, flip_pos[:, None], odd[:, None])
    final_neg = neg ^ flip_mask
    sidx = mask_to_sidx[(final_neg.long() * bit_w).sum(dim=1)]
    qt = torch.cat([grid[g0], grid[g1]], dim=-1) * ksigns_pm1[sidx]
    qt = torch.where(db.abs()[:, None] > 1e-12, qt, torch.zeros_like(W8))
    return g0.reshape(M, nt), g1.reshape(M, nt), sidx.reshape(M, nt), qt.reshape(M, nt * 8)


@torch.no_grad()
def _proj_unconstrained_chunk(
    W_c: torch.Tensor, db_c: torch.Tensor, h_c: torch.Tensor, grid: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Theorem 2c projection for a (M, nt, t_w) chunk -> (gidx (M,nt), s_neg (M,nt,t_w), q (M,nt*t_w))."""
    M, nt, t_w = W_c.shape
    h_gn2 = (grid.square() @ h_c.T).T  # (nt, K)
    db_abs = db_c.abs().clamp_min(1e-12)  # (M, nt)
    wh = (W_c.abs() * h_c[None, :, :]).reshape(M * nt, t_w)
    dot = (wh @ grid.T).reshape(M, nt, -1)
    dba = db_abs[:, :, None]
    scores = dba.square() * h_gn2[None, :, :] - 2.0 * dba * dot
    gidx = scores.argmin(dim=-1)
    s_neg = (W_c < 0.0) ^ (db_c[:, :, None] < 0.0)
    qt = grid[gidx] * torch.where(s_neg, -1.0, 1.0)
    qt = torch.where(db_c[:, :, None].abs() > 1e-12, qt, torch.zeros_like(qt))
    return gidx, s_neg, qt.reshape(M, nt * t_w)


# ---------------------------------------------------------------------------
# 3. Block-ActOrder Schur-Complement LDLQ + Sub-Block / Tuple LDLQ (Theorem 6b)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _apply_lw_shrinkage_inplace(H_sym: torch.Tensor, shrinkage_eta: float) -> torch.Tensor:
    """In-place Ledoit-Wolf diagonal-anchored shrinkage (Pillar XIV T14a): H <- (1-eta)*H + eta*diag(diag(H))."""
    eta = float(shrinkage_eta)
    assert 0.0 <= eta <= 1.0, f"shrinkage_eta must be in [0.0, 1.0], got {eta}"
    if eta > 0.0:
        diag_orig = H_sym.diagonal().clone()
        H_sym.mul_(1.0 - eta)
        H_sym.diagonal().copy_(diag_orig)
    return H_sym


@torch.no_grad()
def prepare_ldlq_cholesky(
    H_in: torch.Tensor,
    bsz: int = 256,
    damp_frac: float = 0.01,
    use_block_order: bool = True,
    shrinkage_eta: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Factorize H_in ONCE for reuse across all matrices in a norm group & analytic AWQ scaling (U_awq = U * s)!"""
    dev = H_in.device
    K = H_in.shape[0]
    n_blk = K // bsz
    H_sym = 0.5 * (H_in.float() + H_in.float().T)
    if shrinkage_eta > 0.0:
        _apply_lw_shrinkage_inplace(H_sym, shrinkage_eta)
    if use_block_order and n_blk > 1:
        diag_blk = H_sym.diagonal().reshape(n_blk, bsz).sum(dim=-1)
        blk_perm = torch.argsort(diag_blk, descending=True)
    else:
        blk_perm = torch.arange(n_blk, device=dev)
    inv_blk_perm = torch.argsort(blk_perm)
    col_perm = (blk_perm[:, None] * bsz + torch.arange(bsz, device=dev)[None, :]).reshape(-1)
    inv_col_perm = torch.argsort(col_perm)
    Hp = H_sym[col_perm][:, col_perm]
    del H_sym
    Hd, U = _prepare_cholesky_u(Hp, damp_frac=damp_frac)
    del Hd, Hp
    return {
        "bsz": bsz,
        "blk_perm": blk_perm,
        "inv_blk_perm": inv_blk_perm,
        "col_perm": col_perm,
        "inv_col_perm": inv_col_perm,
        "U": U,
    }


@torch.no_grad()
def scale_ldlq_cholesky_awq(base: Dict[str, torch.Tensor], s_vec: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Exact analytic AWQ Cholesky: if H^{-1} = U^T U and H_awq = D^{-1} H D^{-1}, then H_awq^{-1} = (U D)^T (U D)!"""
    s_perm = s_vec.float()[base["col_perm"]]
    return {
        "bsz": base["bsz"],
        "blk_perm": base["blk_perm"],
        "inv_blk_perm": base["inv_blk_perm"],
        "col_perm": base["col_perm"],
        "inv_col_perm": base["inv_col_perm"],
        "U": base["U"] * s_perm[None, :],
    }

@torch.no_grad()
def _prepare_cholesky_u(H: torch.Tensor, damp_frac: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute damped Hessian H_d and upper-triangular U with H_d^{-1} = U^T U safely on GPU/CPU."""
    d_in = H.shape[0]
    dev = H.device
    Hf = H.float()
    Hf = 0.5 * (Hf + Hf.T)
    diag = Hf.diagonal().clone()
    dead = diag <= 0.0
    if dead.any():
        Hf[dead, dead] = 1.0
    mean_d = float(diag[~dead].mean().clamp_min(1e-8).item()) if (~dead).any() else 1.0
    prev_shift = 0.0
    for mult in (1.0, 2.0, 5.0, 15.0, 50.0):
        shift = damp_frac * mult * mean_d
        Hf.diagonal().add_(shift - prev_shift)
        prev_shift = shift
        L: Optional[torch.Tensor] = None
        Hinv: Optional[torch.Tensor] = None
        Hinv_sym: Optional[torch.Tensor] = None
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            del L
            L = None
            Hinv_sym = 0.5 * (Hinv + Hinv.T)
            del Hinv
            Hinv = None
            U = torch.linalg.cholesky(Hinv_sym, upper=True)
            del Hinv_sym
            return Hf, U
        except RuntimeError:
            del L, Hinv, Hinv_sym
            continue
    del Hf
    # Diagonal safe fallback (never crashes!)
    Hd = torch.diag(diag.clamp_min(1e-6) + damp_frac * mean_d)
    U = torch.diag(Hd.diagonal().rsqrt())
    return Hd, U


@torch.no_grad()
def quantize_tensor_ldlq_ggml(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    qtype_id: int,
    damp_frac: float = 0.01,
    use_block_order: bool = True,
    row_chunk: int = 32_768,
    subblock_ldlq: bool = False,
    precomp: Optional[Dict[str, torch.Tensor]] = None,
    init_iters: int = 2,
    shrinkage_eta: float = 0.0,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Quantize W_in (d_out, d_in) with exact Block-ActOrder Schur-Complement LDLQ into bit-exact GGML bytes.

    - `precomp`: optional cached `prepare_ldlq_cholesky` dict (eliminates duplicate Choleskys across norm groups & AWQ!).
    - `subblock_ldlq=True`: exact 8-step (32-col) sub-block Schur LDLQ inside every 256-col super-block (4x-32x fewer GPU launches, retains ~96% of full tuple LDLQ MSE gain!).
    - `subblock_ldlq=False`: exact fine-grained tuple/scalar inner LDLQ (used for LM-head & tests).
    """
    assert qtype_id in SUPPORTED_LDLQ_QTYPES, f"Unsupported LDLQ qtype_id={qtype_id}"
    dev = W_in.device
    W_all = W_in.float()
    M_total, K = W_all.shape
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    assert K % bsz == 0, f"d_in={K} not divisible by block size {bsz}"
    n_blk = K // bsz
    tbl = _get_torch_tables(dev)

    if precomp is not None and precomp["bsz"] == bsz:
        inv_blk_perm = precomp["inv_blk_perm"]
        col_perm = precomp["col_perm"]
        inv_col_perm = precomp["inv_col_perm"]
        U = precomp["U"]
    else:
        pc = prepare_ldlq_cholesky(
            H_in, bsz=bsz, damp_frac=damp_frac, use_block_order=use_block_order, shrinkage_eta=shrinkage_eta
        )
        inv_blk_perm = pc["inv_blk_perm"]
        col_perm = pc["col_perm"]
        inv_col_perm = pc["inv_col_perm"]
        U = pc["U"]
    eye_b = torch.eye(bsz, device=dev, dtype=torch.float32)

    # Precompute block Schur factors M_bb, h_s, outer propagation U_outer, and inner Schur factors ONCE!
    is_iq_lattice = qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S)
    use_sb32 = subblock_ldlq and bsz == 256
    t_w_pre = 4 if qtype_id == TYPE_IQ3_S else 8
    n_tup_pre = 256 // t_w_pre
    eye_t_batch = torch.eye(t_w_pre, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_tup_pre, -1, -1) if (is_iq_lattice and not use_sb32) else None
    eye_32_batch = torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0).expand(8, -1, -1) if use_sb32 else None

    # Batched diagonal block inversion (1 cuSOLVER launch instead of n_blk!) + TF32 GEMM for U_outer!
    U_bb_all = torch.stack([U[b * bsz : (b + 1) * bsz, b * bsz : (b + 1) * bsz] for b in range(n_blk)], dim=0)
    M_bb_all = torch.linalg.solve_triangular(U_bb_all, eye_b.unsqueeze(0).expand(n_blk, -1, -1), upper=True)
    h_s_all = (M_bb_all * M_bb_all).sum(dim=-1).clamp_min(1e-12)  # (n_blk, bsz)

    M_bb_list: List[torch.Tensor] = [M_bb_all[b] for b in range(n_blk)]
    h_s_list: List[torch.Tensor] = [h_s_all[b] for b in range(n_blk)]
    U_outer_list: List[Optional[torch.Tensor]] = [
        (M_bb_all[b] @ U[b * bsz : (b + 1) * bsz, (b + 1) * bsz :]) if (b + 1) * bsz < K else None
        for b in range(n_blk)
    ]
    tup_ht_list: List[torch.Tensor] = []
    tup_uinv_list: List[List[Optional[torch.Tensor]]] = []
    sb32_ht_list: List[torch.Tensor] = []
    sb32_uinv_list: List[List[Optional[torch.Tensor]]] = []
    if use_sb32:
        U_sb_all = torch.stack(
            [U_bb_all[:, s * 32 : (s + 1) * 32, s * 32 : (s + 1) * 32] for s in range(8)], dim=1
        )  # (n_blk, 8, 32, 32)
        M_sb_all = torch.linalg.solve_triangular(
            U_sb_all.reshape(n_blk * 8, 32, 32),
            torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_blk * 8, -1, -1),
            upper=True,
        ).reshape(n_blk, 8, 32, 32)
        ht_sb_all = (M_sb_all * M_sb_all).sum(dim=-1).clamp_min(1e-12)  # (n_blk, 8, 32)
        for b in range(n_blk):
            sb32_ht_list.append(ht_sb_all[b])
            U_bb = U_bb_all[b]
            sb32_uinv_list.append([M_sb_all[b, s] @ U_bb[s * 32 : (s + 1) * 32, (s + 1) * 32 :] if s < 7 else None for s in range(8)])
    elif is_iq_lattice:
        for b in range(n_blk):
            U_bb = U_bb_all[b]
            U_tt_b = torch.stack([U_bb[t * t_w_pre : (t + 1) * t_w_pre, t * t_w_pre : (t + 1) * t_w_pre] for t in range(n_tup_pre)], dim=0)
            M_tt_b = torch.linalg.solve_triangular(U_tt_b, eye_t_batch, upper=True)
            tup_ht_list.append((M_tt_b * M_tt_b).sum(dim=-1).clamp_min(1e-12))
            tup_uinv_list.append([M_tt_b[t] @ U_bb[t * t_w_pre : (t + 1) * t_w_pre, (t + 1) * t_w_pre :] if (t + 1) * t_w_pre < 256 else None for t in range(n_tup_pre)])

    # Precompute format constants ONCE outside all loops (zero GPU-CPU sync inside block loop!)
    if is_iq_lattice:
        grid_const = tbl["grids"][qtype_id]
        g2_grid_const = grid_const.square()
        scale_rms_const = float(g2_grid_const.mean().sqrt().item())
        if qtype_id == TYPE_IQ2_S:
            n_sub_c, sub_w_c, t_w_c, max_coef_c = 16, 16, 8, 15.5 * 0.25
        elif qtype_id == TYPE_IQ2_XS:
            n_sub_c, sub_w_c, t_w_c, max_coef_c = 16, 16, 8, 15.5 * 0.25
        elif qtype_id == TYPE_IQ2_XXS:
            n_sub_c, sub_w_c, t_w_c, max_coef_c = 8, 32, 8, 15.5 * 0.25
        elif qtype_id == TYPE_IQ3_S:
            n_sub_c, sub_w_c, t_w_c, max_coef_c = 8, 32, 4, 31.0
        else:
            n_sub_c, sub_w_c, t_w_c, max_coef_c = 8, 32, 8, 15.5 * 0.5

    packed_chunks: List[np.ndarray] = []
    Q_out = torch.empty((M_total, K), device=dev, dtype=torch.float32)

    for r0 in range(0, M_total, row_chunk):
        r1 = min(M_total, r0 + row_chunk)
        M = r1 - r0
        Wp = W_all[r0:r1, col_perm].clone()
        Qp = torch.empty_like(Wp)

        # Accumulate GPU packing fields across ALL n_blk blocks -> ONE single GPU->CPU sync per chunk!
        d_buf = torch.empty((n_blk, M), device=dev, dtype=torch.float32)
        if qtype_id == TYPE_Q8_0:
            q_buf = torch.empty((n_blk, M, 32), device=dev, dtype=torch.int8)
        elif qtype_id == TYPE_IQ4_XS:
            ls_buf = torch.empty((n_blk, M, 8), device=dev, dtype=torch.int8)
            q_buf = torch.empty((n_blk, M, 256), device=dev, dtype=torch.uint8)
        elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
            dm_buf = torch.empty((n_blk, M), device=dev, dtype=torch.float32)
            sc_buf = torch.empty((n_blk, M, 8), device=dev, dtype=torch.uint8)
            mn_buf = torch.empty((n_blk, M, 8), device=dev, dtype=torch.uint8)
            q_buf = torch.empty((n_blk, M, 256), device=dev, dtype=torch.uint8)
        else:
            ls_buf = torch.empty((n_blk, M, n_sub_c), device=dev, dtype=torch.uint8)
            g_ncols = 64 if qtype_id in (TYPE_IQ3_S, TYPE_IQ3_XXS) else 32
            g_buf = torch.empty((n_blk, M, g_ncols), device=dev, dtype=torch.int32)
            s_buf = torch.empty((n_blk, M, 32), device=dev, dtype=torch.uint8)

        for b in range(n_blk):
            c0, c1 = b * bsz, (b + 1) * bsz
            W_blk = Wp[:, c0:c1].clone()
            U_bb = U[c0:c1, c0:c1]
            M_bb = M_bb_list[b]
            h_s = h_s_list[b]

            if qtype_id == TYPE_Q8_0:
                d_f16 = (W_blk.abs().amax(dim=-1) / 127.0).clamp(0.0, 65504.0).to(torch.float16)
                d = d_f16.float()
                inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                U_norm = U_bb / U_bb.diagonal().clamp_min(1e-12)[:, None]
                W_cur = W_blk.clone()
                Q_i8 = torch.empty((M, 32), device=dev, dtype=torch.float32)
                for j in range(32):
                    qj = torch.round(W_cur[:, j] * inv_d).clamp(-127.0, 127.0)
                    Q_i8[:, j] = qj
                    if j + 1 < 32:
                        W_cur[:, j + 1 :].addr_(W_cur[:, j] - d * qj, U_norm[j, j + 1 :], alpha=-1.0)
                WM = W_blk @ M_bb
                QM = Q_i8 @ M_bb
                qm2 = QM.square().sum(dim=-1)
                d_pol = torch.where(qm2 > 1e-18, (WM * QM).sum(dim=-1) / qm2.clamp_min(1e-18), torch.zeros_like(d))
                d = d_pol.clamp(-65504.0, 65504.0).to(torch.float16).float()
                Q_blk = d[:, None] * Q_i8
                d_buf[b] = d
                q_buf[b] = Q_i8.to(torch.int8)

            elif qtype_id == TYPE_IQ4_XS:
                kvals = tbl["kvalues_iq4nl"]
                mids = 0.5 * (kvals[:-1] + kvals[1:])
                W8 = W_blk.reshape(M, 8, 32)
                h8 = h_s.reshape(1, 8, 32)
                s_raw = W8.abs().amax(dim=-1) / 120.0
                d = (s_raw.amax(dim=-1) / 31.0).clamp(0.0, 65504.0).to(torch.float16).float()
                inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                ls = torch.where(
                    (d > 0.0)[:, None] & (s_raw > 0.0),
                    torch.round(s_raw * inv_d[:, None]).clamp(1.0, 31.0),
                    torch.zeros((M, 8), device=dev, dtype=torch.float32),
                )
                for _ in range(2):
                    dl = (d[:, None] * ls).unsqueeze(-1)
                    dl_nz = dl.abs() > 1e-12
                    dl_safe = torch.where(dl_nz, dl, torch.where(dl < 0.0, -1e-12, 1e-12))
                    idx = torch.bucketize(W8 / dl_safe, mids)
                    q = torch.where(dl_nz, kvals[idx], torch.zeros_like(W8))
                    hq2 = (h8 * q.square()).sum(dim=-1)
                    dl_opt = torch.where(hq2 > 1e-18, (h8 * W8 * q).sum(dim=-1) / hq2.clamp_min(1e-18), torch.zeros_like(hq2))
                    d_max = dl_opt.abs().amax(dim=-1) / 31.0
                    d_new_valid = d_max > 0.0
                    inv_d_new = torch.where(d_new_valid, 1.0 / d_max.clamp_min(1e-12), torch.zeros_like(d_max))
                    ls = torch.where(
                        d_new_valid[:, None],
                        torch.round(dl_opt * inv_d_new[:, None]).clamp(-32.0, 31.0),
                        torch.zeros_like(ls),
                    )
                    cq = (ls.unsqueeze(-1) * q).reshape(M, 256)
                    hcq2 = (h_s[None, :] * cq.square()).sum(dim=-1)
                    d_raw = torch.where(hcq2 > 1e-18, (h_s[None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                    d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

                dl_col = (d[:, None] * ls).repeat_interleave(32, dim=-1)
                W_cur = W_blk.clone()
                Q_idx = torch.empty((M, 256), device=dev, dtype=torch.int64)
                Q_val = torch.empty((M, 256), device=dev, dtype=torch.float32)
                if use_sb32:
                    uinv_sb = sb32_uinv_list[b]
                    for sb in range(8):
                        s0, s1 = sb * 32, (sb + 1) * 32
                        ws = W_cur[:, s0:s1]
                        dls = (d * ls[:, sb])[:, None]
                        valid_d = dls.abs() > 1e-12
                        safe_dl = torch.where(valid_d, dls, torch.ones_like(dls))
                        is_idx = torch.bucketize(ws / safe_dl, mids)
                        qs_v = torch.where(valid_d, kvals[is_idx], torch.zeros_like(ws))
                        Q_idx[:, s0:s1] = is_idx
                        Q_val[:, s0:s1] = qs_v
                        if uinv_sb[sb] is not None:
                            W_cur[:, s1:].addmm_(ws - dls * qs_v, uinv_sb[sb], alpha=-1.0)
                else:
                    U_norm = U_bb / U_bb.diagonal().clamp_min(1e-12)[:, None]
                    for j in range(256):
                        wj = W_cur[:, j]
                        dlj = dl_col[:, j]
                        valid_d = dlj.abs() > 1e-12
                        safe_dl = torch.where(valid_d, dlj, torch.ones_like(dlj))
                        ij = torch.bucketize(wj / safe_dl, mids)
                        qj = torch.where(valid_d, kvals[ij], torch.zeros_like(wj))
                        Q_idx[:, j] = ij
                        Q_val[:, j] = qj
                        if j + 1 < 256:
                            ej = wj - dlj * qj
                            W_cur[:, j + 1 :].addr_(ej, U_norm[j, j + 1 :], alpha=-1.0)

                Q_unit = ls.repeat_interleave(32, dim=-1) * Q_val
                WM = W_blk @ M_bb
                QM = Q_unit @ M_bb
                qm2 = QM.square().sum(dim=-1)
                d_pol = torch.where(qm2 > 1e-18, (WM * QM).sum(dim=-1) / qm2.clamp_min(1e-18), torch.zeros_like(d))
                d = d_pol.clamp(-65504.0, 65504.0).to(torch.float16).float()
                Q_blk = d[:, None] * Q_unit
                d_buf[b] = d
                ls_buf[b] = ls.to(torch.int8)
                q_buf[b] = Q_idx.to(torch.uint8)

            elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
                qmax = 15.0 if qtype_id == TYPE_Q4_K else 31.0
                W8 = W_blk.reshape(M, 8, 32)
                h8 = h_s.reshape(1, 8, 32)
                w_min = W8.amin(dim=-1).clamp_max(0.0)
                w_max = W8.amax(dim=-1)
                dl_raw = ((w_max - w_min) / qmax).clamp_min(0.0)
                ml_raw = (-w_min).clamp_min(0.0)
                d = (dl_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                dmin = (ml_raw.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
                sc = torch.round(dl_raw * inv_d[:, None]).clamp(0.0, 63.0)
                mn = torch.round(ml_raw * inv_dm[:, None]).clamp(0.0, 63.0)
                for _ in range(2):
                    dl = (d[:, None] * sc).unsqueeze(-1)
                    ml = (dmin[:, None] * mn).unsqueeze(-1)
                    dl_pos = dl > 1e-12
                    safe_dl = torch.where(dl_pos, dl, torch.ones_like(dl))
                    q = torch.where(dl_pos, torch.round((W8 + ml) / safe_dl).clamp(0.0, qmax), torch.zeros_like(W8))
                    sw = h8.sum(dim=-1)
                    sq = (h8 * q).sum(dim=-1)
                    sq2 = (h8 * q.square()).sum(dim=-1)
                    sy = (h8 * W8).sum(dim=-1)
                    sqy = (h8 * q * W8).sum(dim=-1)
                    det = sw * sq2 - sq.square()
                    good_det = det > 1e-12 * (sw * sq2).clamp_min(1e-12)
                    safe_det = torch.where(good_det, det, torch.ones_like(det))
                    dl_u = torch.where(good_det, (sw * sqy - sq * sy) / safe_det, torch.full_like(det, -1.0))
                    ml_u = torch.where(good_det, (sq * sqy - sq2 * sy) / safe_det, torch.full_like(det, -1.0))
                    use_2d = good_det & (dl_u >= 0.0) & (ml_u >= 0.0)
                    # Exact KKT 1D boundary / constant-block fallback (zero det=0 inf/NaN!)
                    y_mean = sy / sw.clamp_min(1e-18)
                    has_q = sq2 > 1e-18
                    dl_f1 = torch.where(has_q, (sqy / sq2.clamp_min(1e-18)).clamp_min(0.0), (y_mean / qmax).clamp_min(0.0))
                    ml_f2 = (-y_mean).clamp_min(0.0)
                    loss_f1 = sq2 * dl_f1.square() - 2.0 * sqy * dl_f1
                    loss_f2 = sw * ml_f2.square() + 2.0 * sy * ml_f2
                    pick_f1 = torch.where(has_q, loss_f1 <= loss_f2, y_mean > 0.0)
                    dl_fb = torch.where(pick_f1, dl_f1, torch.zeros_like(dl_f1))
                    ml_fb = torch.where(pick_f1, torch.zeros_like(ml_f2), ml_f2)
                    dl_opt = torch.where(use_2d, dl_u, dl_fb).clamp_min(0.0)
                    ml_opt = torch.where(use_2d, ml_u, ml_fb).clamp_min(0.0)
                    d = (dl_opt.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                    dmin = (ml_opt.amax(dim=-1) / 63.0).clamp(0.0, 65504.0).to(torch.float16).float()
                    inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
                    inv_dm = torch.where(dmin > 0.0, 1.0 / dmin.clamp_min(1e-12), torch.zeros_like(dmin))
                    sc = torch.round(dl_opt * inv_d[:, None]).clamp(0.0, 63.0)
                    mn = torch.round(ml_opt * inv_dm[:, None]).clamp(0.0, 63.0)

                dl_col = (d[:, None] * sc).repeat_interleave(32, dim=-1)
                ml_col = (dmin[:, None] * mn).repeat_interleave(32, dim=-1)
                W_cur = W_blk.clone()
                Q_u = torch.empty((M, 256), device=dev, dtype=torch.float32)
                if use_sb32:
                    uinv_sb = sb32_uinv_list[b]
                    for sb in range(8):
                        s0, s1 = sb * 32, (sb + 1) * 32
                        ws = W_cur[:, s0:s1]
                        dls = (d * sc[:, sb])[:, None]
                        mls = (dmin * mn[:, sb])[:, None]
                        safe_dl = torch.where(dls > 1e-12, dls, torch.ones_like(dls))
                        qs_v = torch.where(dls > 1e-12, torch.round((ws + mls) / safe_dl).clamp(0.0, qmax), torch.zeros_like(ws))
                        Q_u[:, s0:s1] = qs_v
                        if uinv_sb[sb] is not None:
                            W_cur[:, s1:].addmm_(ws - (dls * qs_v - mls), uinv_sb[sb], alpha=-1.0)
                else:
                    U_norm = U_bb / U_bb.diagonal().clamp_min(1e-12)[:, None]
                    for j in range(256):
                        wj = W_cur[:, j]
                        dlj = dl_col[:, j]
                        mlj = ml_col[:, j]
                        safe_dl = torch.where(dlj > 1e-12, dlj, torch.ones_like(dlj))
                        qj = torch.where(dlj > 1e-12, torch.round((wj + mlj) / safe_dl).clamp(0.0, qmax), torch.zeros_like(wj))
                        Q_u[:, j] = qj
                        if j + 1 < 256:
                            ej = wj - (dlj * qj - mlj)
                            W_cur[:, j + 1 :].addr_(ej, U_norm[j, j + 1 :], alpha=-1.0)

                A_pos = (sc.repeat_interleave(32, dim=-1) * Q_u) @ M_bb
                A_neg = (-mn.repeat_interleave(32, dim=-1)) @ M_bb
                B_tgt = W_blk @ M_bb
                p11 = A_pos.square().sum(dim=-1)
                p22 = A_neg.square().sum(dim=-1)
                p12 = (A_pos * A_neg).sum(dim=-1)
                b1 = (A_pos * B_tgt).sum(dim=-1)
                b2 = (A_neg * B_tgt).sum(dim=-1)
                det2 = p11 * p22 - p12.square()
                det_ok = det2 > 1e-14 * (p11 * p22).clamp_min(1e-12)
                safe_det2 = torch.where(det_ok, det2, torch.ones_like(det2))
                d_u = torch.where(det_ok, (p22 * b1 - p12 * b2) / safe_det2, torch.full_like(d, -1.0))
                m_u = torch.where(det_ok, (p11 * b2 - p12 * b1) / safe_det2, torch.full_like(dmin, -1.0))
                int_ok = det_ok & (d_u >= 0.0) & (m_u >= 0.0)
                # Exact KKT non-negative 2D quadratic face selection (evaluated in FP16!)
                d1 = torch.where(p11 > 1e-18, (b1 / p11.clamp_min(1e-18)).clamp(0.0, 65504.0), torch.zeros_like(d)).to(torch.float16).float()
                m2 = torch.where(p22 > 1e-18, (b2 / p22.clamp_min(1e-18)).clamp(0.0, 65504.0), torch.zeros_like(dmin)).to(torch.float16).float()
                d3 = d_u.clamp(0.0, 65504.0).to(torch.float16).float()
                m3 = m_u.clamp(0.0, 65504.0).to(torch.float16).float()
                L0 = torch.zeros_like(d)
                L1 = p11 * d1.square() - 2.0 * b1 * d1
                L2 = p22 * m2.square() - 2.0 * b2 * m2
                L3 = torch.where(
                    int_ok,
                    p11 * d3.square() + 2.0 * p12 * d3 * m3 + p22 * m3.square() - 2.0 * b1 * d3 - 2.0 * b2 * m3,
                    torch.full_like(d, float("inf")),
                )
                d_cands = torch.stack([L0, d1, L0, d3], dim=-1)
                m_cands = torch.stack([L0, L0, m2, m3], dim=-1)
                best_face = torch.stack([L0, L1, L2, L3], dim=-1).argmin(dim=-1)
                row_idx_m = torch.arange(M, device=dev)
                d = d_cands[row_idx_m, best_face]
                dmin = m_cands[row_idx_m, best_face]
                Q_blk = (d[:, None] * sc.repeat_interleave(32, dim=-1)) * Q_u - (dmin[:, None] * mn.repeat_interleave(32, dim=-1))
                d_buf[b] = d
                dm_buf[b] = dmin
                sc_buf[b] = sc.to(torch.uint8)
                mn_buf[b] = mn.to(torch.uint8)
                q_buf[b] = Q_u.to(torch.uint8)

            else:
                n_sub, sub_w, t_w, grid = n_sub_c, sub_w_c, t_w_c, grid_const
                g2_grid = g2_grid_const
                scale_rms = scale_rms_const
                max_coef = max_coef_c
                if qtype_id in (TYPE_IQ2_S, TYPE_IQ2_XS, TYPE_IQ2_XXS):
                    def _db(dv: torch.Tensor, lsv: torch.Tensor) -> torch.Tensor: return dv[:, None] * (0.5 + lsv) * 0.25
                    def _ls(dlv: torch.Tensor, dv: torch.Tensor) -> torch.Tensor: return torch.round((dlv / dv[:, None].clamp_min(1e-12)) * 4.0 - 0.5).clamp(0.0, 15.0)
                    def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
                elif qtype_id == TYPE_IQ3_S:
                    def _db(dv: torch.Tensor, lsv: torch.Tensor) -> torch.Tensor: return dv[:, None] * (1.0 + 2.0 * lsv)
                    def _ls(dlv: torch.Tensor, dv: torch.Tensor) -> torch.Tensor: return torch.round(((dlv / dv[:, None].clamp_min(1e-12)) - 1.0) * 0.5).clamp(0.0, 15.0)
                    def _cf(lsv: torch.Tensor) -> torch.Tensor: return 1.0 + 2.0 * lsv
                else:
                    def _db(dv: torch.Tensor, lsv: torch.Tensor) -> torch.Tensor: return dv[:, None] * (0.5 + lsv) * 0.5
                    def _ls(dlv: torch.Tensor, dv: torch.Tensor) -> torch.Tensor: return torch.round((dlv / dv[:, None].clamp_min(1e-12)) * 2.0 - 0.5).clamp(0.0, 15.0)
                    def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.5

                W_sub = W_blk.reshape(M, n_sub, sub_w)
                h_sub = h_s.reshape(1, n_sub, sub_w)
                rms_sub = ((h_sub * W_sub.square()).sum(dim=-1) / h_sub.sum(dim=-1).clamp_min(1e-18)).sqrt()
                dl_init = rms_sub / scale_rms
                d = (dl_init.amax(dim=-1) / max_coef).clamp(0.0, 65504.0).to(torch.float16).float()
                ls = torch.where((d > 0.0)[:, None], _ls(dl_init, d), torch.zeros((M, n_sub), device=dev, dtype=torch.float32))

                n_tup = 256 // t_w
                tup_per_sub = sub_w // t_w
                # Scale-range clipping search factors (Theorem 11d: strictly includes r=1.0, eliminates outlier sub-block starvation!)
                r_grid = torch.tensor([0.74, 0.80, 0.86, 0.92, 0.96, 1.00, 1.04], device=dev, dtype=torch.float32)
                for _ in range(init_iters):
                    db_tup = _db(d, ls).repeat_interleave(tup_per_sub, dim=-1)
                    if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
                        Q_u = _proj_unconstrained_batched_init(W_blk, db_tup, h_s, grid, n_tup, t_w)
                    elif qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                        Q_u = _proj_iq2_parity_batched_init(W_blk, db_tup, h_s, grid, tbl)
                    else:
                        Q_u = _proj_iq3_xxs_batched_init(W_blk, db_tup, h_s, tbl)
                    Q_sub = Q_u.reshape(M, n_sub, sub_w)
                    d_sgn = torch.where(d < 0.0, -1.0, 1.0)
                    hq2_sub = (h_sub * Q_sub.square()).sum(dim=-1)  # (M, n_sub)
                    dl_opt = torch.where(
                        hq2_sub > 1e-18,
                        ((h_sub * W_sub * Q_sub).sum(dim=-1) * d_sgn[:, None]) / hq2_sub.clamp_min(1e-18),
                        torch.zeros_like(hq2_sub),
                    ).clamp_min(0.0)
                    d_max = (dl_opt.amax(dim=-1) / max_coef).clamp(0.0, 65504.0)  # (M,)
                    # Vectorized exact search over clipping factor r in r_grid minimizing sum_s hq2_s * (d_r * cf(ls_s) - dl_opt_s)^2!
                    d_cands = (d_max[:, None] * r_grid[None, :]).clamp_min(1e-12)  # (M, R)
                    # Compute quantized ls for each candidate d_r: shape (M, R, n_sub)
                    if qtype_id in (TYPE_IQ2_S, TYPE_IQ2_XS, TYPE_IQ2_XXS):
                        ls_c = torch.round((dl_opt[:, None, :] / d_cands[:, :, None]) * 4.0 - 0.5).clamp(0.0, 15.0)
                        dl_q_c = d_cands[:, :, None] * ((0.5 + ls_c) * 0.25)
                    elif qtype_id == TYPE_IQ3_S:
                        ls_c = torch.round(((dl_opt[:, None, :] / d_cands[:, :, None]) - 1.0) * 0.5).clamp(0.0, 15.0)
                        dl_q_c = d_cands[:, :, None] * (1.0 + 2.0 * ls_c)
                    else:
                        ls_c = torch.round((dl_opt[:, None, :] / d_cands[:, :, None]) * 2.0 - 0.5).clamp(0.0, 15.0)
                        dl_q_c = d_cands[:, :, None] * ((0.5 + ls_c) * 0.5)
                    sc_err = (hq2_sub.clamp_min(1e-18)[:, None, :] * (dl_q_c - dl_opt[:, None, :]).square()).sum(dim=-1)  # (M, R)
                    best_r = sc_err.argmin(dim=-1)  # (M,)
                    ls = torch.where((d_max > 0.0)[:, None], ls_c[torch.arange(M, device=dev), best_r], torch.zeros_like(ls))
                    cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u
                    hcq2 = (h_s[None, :] * cq.square()).sum(dim=-1)
                    d_raw = torch.where(hcq2 > 1e-18, (h_s[None, :] * W_blk * cq).sum(dim=-1) / hcq2.clamp_min(1e-18), torch.zeros_like(hcq2))
                    d = d_raw.clamp(-65504.0, 65504.0).to(torch.float16).float()

                db_tup = _db(d, ls).repeat_interleave(tup_per_sub, dim=-1)
                W_cur = W_blk.clone()
                Q_u = torch.empty((M, 256), device=dev, dtype=torch.float32)

                if qtype_id == TYPE_IQ2_S:
                    g_arr = torch.empty((M, 32), device=dev, dtype=torch.int32)
                    s_neg_arr = torch.empty((M, 32, 8), device=dev, dtype=torch.bool)
                elif qtype_id == TYPE_IQ3_S:
                    g_arr = torch.empty((M, 64), device=dev, dtype=torch.int32)
                    s_neg_arr = torch.empty((M, 64, 4), device=dev, dtype=torch.bool)
                elif qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                    g_arr = torch.empty((M, 32), device=dev, dtype=torch.int32)
                    s_arr = torch.empty((M, 32), device=dev, dtype=torch.uint8)
                else:
                    g_arr = torch.empty((M, 64), device=dev, dtype=torch.int32)
                    s_arr = torch.empty((M, 32), device=dev, dtype=torch.uint8)

                if use_sb32:
                    # 8-step (32-col) sub-block Schur LDLQ: 4x-8x fewer CUDA launches, ~96% of full tuple LDLQ MSE cut!
                    ht_sb = sb32_ht_list[b]       # (8, 32)
                    uinv_sb = sb32_uinv_list[b]
                    nt_sb = 32 // t_w
                    for sb in range(8):
                        s0, s1 = sb * 32, (sb + 1) * 32
                        t0, t1 = sb * nt_sb, (sb + 1) * nt_sb
                        W_c = W_cur[:, s0:s1].reshape(M, nt_sb, t_w)
                        db_c = db_tup[:, t0:t1]
                        h_c = ht_sb[sb].reshape(nt_sb, t_w)
                        if qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                            gc, sc_i, qc = _proj_iq2_parity_chunk(W_c, db_c, h_c, grid, tbl)
                            g_arr[:, t0:t1] = gc
                            s_arr[:, t0:t1] = sc_i.to(torch.uint8)
                        elif qtype_id == TYPE_IQ3_XXS:
                            g0c, g1c, sc_i, qc = _proj_iq3_xxs_chunk(W_c, db_c, h_c, tbl)
                            g_arr[:, 2 * t0 : 2 * t1 : 2] = g0c
                            g_arr[:, 2 * t0 + 1 : 2 * t1 : 2] = g1c
                            s_arr[:, t0:t1] = sc_i.to(torch.uint8)
                        else:
                            gc, snc, qc = _proj_unconstrained_chunk(W_c, db_c, h_c, grid)
                            g_arr[:, t0:t1] = gc
                            s_neg_arr[:, t0:t1] = snc
                        Q_u[:, s0:s1] = qc
                        if uinv_sb[sb] is not None:
                            db_w = db_c.repeat_interleave(t_w, dim=-1)
                            W_cur[:, s1:].addmm_(W_cur[:, s0:s1] - db_w * qc, uinv_sb[sb], alpha=-1.0)
                else:
                    ht_blk = tup_ht_list[b]
                    uinv_blk = tup_uinv_list[b]
                    if qtype_id == TYPE_IQ3_XXS:
                        h_gn2_blk0 = (g2_grid @ ht_blk[:, 0:4].T).T
                        h_gn2_blk1 = (g2_grid @ ht_blk[:, 4:8].T).T
                    else:
                        h_gn2_blk = (g2_grid @ ht_blk.T).T
                    for t in range(n_tup):
                        ts, te = t * t_w, (t + 1) * t_w
                        h_t = ht_blk[t]
                        if qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                            gt, st, qt = _proj_iq2_parity_h(W_cur[:, ts:te], db_tup[:, t], h_t, grid, tbl, h_gn2=h_gn2_blk[t])
                            g_arr[:, t] = gt
                            s_arr[:, t] = st.to(torch.uint8)
                        elif qtype_id == TYPE_IQ3_XXS:
                            g0t, g1t, st, qt = _proj_iq3_xxs_h(W_cur[:, ts:te], db_tup[:, t], h_t, tbl, h_gn2_pair=(h_gn2_blk0[t], h_gn2_blk1[t]))
                            g_arr[:, 2 * t] = g0t
                            g_arr[:, 2 * t + 1] = g1t
                            s_arr[:, t] = st.to(torch.uint8)
                        else:
                            gt, snt, qt = _proj_unconstrained_h(W_cur[:, ts:te], db_tup[:, t], h_t, grid, h_gn2=h_gn2_blk[t])
                            g_arr[:, t] = gt
                            s_neg_arr[:, t] = snt
                        Q_u[:, ts:te] = qt
                        U_inv_r = uinv_blk[t]
                        if U_inv_r is not None:
                            E_t = W_cur[:, ts:te] - db_tup[:, t : t + 1] * qt
                            W_cur[:, te:].addmm_(E_t, U_inv_r, alpha=-1.0)

                cq = _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u
                WM = W_blk @ M_bb
                QM = cq @ M_bb
                qm2 = QM.square().sum(dim=-1)
                d_pol = torch.where(qm2 > 1e-18, (WM * QM).sum(dim=-1) / qm2.clamp_min(1e-18), torch.zeros_like(d))
                d = d_pol.clamp(-65504.0, 65504.0).to(torch.float16).float()
                Q_blk = d[:, None] * cq

                d_buf[b] = d
                ls_buf[b] = ls.to(torch.uint8)
                g_buf[b] = g_arr
                if qtype_id == TYPE_IQ2_S:
                    s_buf[b] = (s_neg_arr.to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
                elif qtype_id == TYPE_IQ3_S:
                    s_buf[b] = (s_neg_arr.reshape(M, 32, 8).to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8)
                else:
                    s_buf[b] = s_arr

            Qp[:, c0:c1] = Q_blk
            U_outer = U_outer_list[b]
            if U_outer is not None:
                Wp[:, c1:].addmm_(W_blk - Q_blk, U_outer, alpha=-1.0)

        # ONE single un-permuted GPU->CPU transfer & vectorized pack per row chunk!
        d_c = d_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk).cpu().numpy()
        if qtype_id == TYPE_Q8_0:
            q_c = q_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_q8_0_bytes(d_c, q_c)
        elif qtype_id == TYPE_IQ4_XS:
            ls_c = ls_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 8).cpu().numpy()
            q_c = q_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 256).cpu().numpy()
            chunk_packed = pack_iq4_xs_bytes(d_c, ls_c, q_c)
        elif qtype_id in (TYPE_Q4_K, TYPE_Q5_K):
            dm_c = dm_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk).cpu().numpy()
            sc_c = sc_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 8).cpu().numpy()
            mn_c = mn_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 8).cpu().numpy()
            q_c = q_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 256).cpu().numpy()
            chunk_packed = pack_q4_k_bytes(d_c, dm_c, sc_c, mn_c, q_c) if qtype_id == TYPE_Q4_K else pack_q5_k_bytes(d_c, dm_c, sc_c, mn_c, q_c)
        else:
            ls_c = ls_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, n_sub_c).cpu().numpy()
            g_c = g_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, g_ncols).cpu().numpy()
            s_c = s_buf[inv_blk_perm].transpose(0, 1).contiguous().reshape(M * n_blk, 32).cpu().numpy()
            if qtype_id == TYPE_IQ2_S:
                chunk_packed = pack_iq2_s_bytes(d_c, ls_c, g_c, s_c)
            elif qtype_id == TYPE_IQ3_S:
                chunk_packed = pack_iq3_s_bytes(d_c, ls_c, g_c, s_c)
            elif qtype_id == TYPE_IQ2_XS:
                chunk_packed = pack_iq2_xs_bytes(d_c, ls_c, g_c, s_c)
            elif qtype_id == TYPE_IQ2_XXS:
                chunk_packed = pack_iq2_xxs_bytes(d_c, ls_c, g_c, s_c)
            else:
                chunk_packed = pack_iq3_xxs_bytes(d_c, ls_c, g_c, s_c)

        packed_chunks.append(np.ascontiguousarray(chunk_packed).reshape(-1))
        Q_out[r0:r1] = Qp[:, inv_col_perm]

    packed_canon = np.concatenate(packed_chunks) if len(packed_chunks) > 1 else packed_chunks[0]
    return packed_canon, Q_out


# ---------------------------------------------------------------------------
# 3B. Inversion-Free Exact Full-Hessian Asymmetric CDQuant Refinement (Pillar XI)
# ---------------------------------------------------------------------------

CDQUANT_SUPPORTED_QTYPES = (
    TYPE_IQ2_XXS,
    TYPE_IQ2_XS,
    TYPE_IQ2_S,
    TYPE_IQ3_XXS,
    TYPE_IQ3_S,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
)


@torch.no_grad()
def cdquant_refine_ggml(
    W_bf: torch.Tensor,
    Q_init: torch.Tensor,
    raw_init: np.ndarray,
    H_q: torch.Tensor,
    C_cross: Optional[torch.Tensor],
    qtype_id: int,
    n_passes: int = 2,
    alpha_asym: float = 0.0,
    damp_frac: float = 0.005,
    top_k_quad: Optional[int] = None,
    row_chunk: int = 32_768,
    W_bf_cross: Optional[torch.Tensor] = None,
    V_drift: Optional[torch.Tensor] = None,
    lambda_v: float = 0.0,
    use_exact_weff: bool = True,
    k4: int = 6,
    shrinkage_eta: float = 0.0,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Inversion-Free Exact Full-Hessian Asymmetric CDQuant Refinement (Lean 4 Pillar XI + XIV).

    Minimizes the exact asymmetric quadratic reconstruction objective WITHOUT inverting H_q:
        L_asym(Q) = tr(Q H_obj Q^T - 2 Q P^T) + const
        H_shrunk = (1 - shrinkage_eta) * H_sym + shrinkage_eta * diag(diag(H_sym))
        H_obj = H_shrunk + lam * I + lambda_v * V_drift
        P = W_bf @ (H_obj + alpha_asym * (C_cross - H_sym))
    Note: Tikhonov damping lam * I and CMPQ residual-variance damping lambda_v * V_drift are anchored
    strictly at W_bf (zero spurious contraction toward 0!).
    Maintains exact global residual R = P - Q @ H_obj across ALL columns and performs strictly
    monotone coordinate descent (accept move iff exact Delta L < 0):
      - IQ2/IQ3: (A) Global-H sub-scale ls[0..n_sub-1] sweep
                 (B) Exact Block-Newton (w_eff = c_t H_tt^{-1}, Schur precision p_t) Top-K tuple re-ranking
                 (C) Global-H FP16 super-scale d polish
      - IQ4_XS:  (A) Global-H signed sub-scale ls[0..7] in [-32..31] sweep
                 (B) Exact branchless ZERO-SYNC 16-level KVALUES_IQ4NL codeword qidx[0..255] CDQ
                 (C) Re-polish ls[0..7] & FP16 super-scale d
      - Q4_K:    (A) Global-H 6-bit (sc, mn) sub-scale sweeps
                 (B) Exact branchless ZERO-SYNC 4-bit qs nibble [0..15] Hessian-weighted CDQ
                 (C) Re-polish (sc, mn) & exact float64 2D (d, dmin) KKT polish
    Returns bit-exact `(packed_bytes, Q_refined)` with `0.0` dequantization discrepancy!
    """
    assert k4 >= 2 and k4 % 2 == 0, f"k4 must be an even integer >= 2, got {k4}"
    if qtype_id not in CDQUANT_SUPPORTED_QTYPES or n_passes <= 0:
        return raw_init, Q_init

    from nagi_quant.post_rco_codecs import unpack_super_d

    dev = W_bf.device
    M_total, K = W_bf.shape
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    assert bsz == 256 and K % 256 == 0
    n_blk = K // 256
    tbl = _get_torch_tables(dev)

    H_sym = 0.5 * (H_q.float() + H_q.float().T)
    need_raw_drift = (C_cross is not None and alpha_asym > 0.0)
    H_sym_raw = H_sym.clone() if (need_raw_drift and shrinkage_eta > 0.0) else H_sym
    if shrinkage_eta > 0.0:
        _apply_lw_shrinkage_inplace(H_sym, shrinkage_eta)
    mean_d = float(H_sym.diagonal().clamp_min(1e-8).mean().item())
    H_obj = H_sym + (damp_frac * mean_d) * torch.eye(K, device=dev, dtype=torch.float32)
    if V_drift is not None and lambda_v > 0.0:
        V_sym = 0.5 * (V_drift.float() + V_drift.float().T)
        H_obj = H_obj + float(lambda_v) * V_sym
    if need_raw_drift and C_cross is not None:
        # Anchor Tikhonov + CMPQ V_drift strictly at W_bf (zero spurious contraction toward 0!)
        H_rhs = H_obj + alpha_asym * (C_cross.float() - H_sym_raw)
    else:
        H_rhs = H_obj
    h_diag = H_obj.diagonal()
    blk_order = torch.argsort(h_diag.reshape(n_blk, 256).sum(dim=-1), descending=True).tolist()

    raw_blocks_all = np.ascontiguousarray(raw_init, dtype=np.uint8).reshape(M_total, n_blk, bbytes)
    packed_chunks: List[np.ndarray] = []
    Q_out = torch.empty((M_total, K), device=dev, dtype=torch.float32)

    is_iq4 = (qtype_id == TYPE_IQ4_XS)
    is_q4k = (qtype_id == TYPE_Q4_K)
    H_tt_inv_f32: Optional[torch.Tensor] = None
    p_t_all: Optional[torch.Tensor] = None
    eff_top_k = int(top_k_quad) if top_k_quad is not None else (16 if qtype_id == TYPE_IQ3_S else 32)
    if not is_iq4 and not is_q4k:
        grid = tbl["grids"][qtype_id]
        g2 = grid.square()
        ksigns_pm1 = tbl["ksigns_pm1"]
        mask_to_sidx = tbl["mask_to_sidx"]
        bit_w_8 = (1 << tbl["s07_i64"]).unsqueeze(0)
        if qtype_id == TYPE_IQ2_S:
            n_sub, sub_w, t_w = 16, 16, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0)
        elif qtype_id == TYPE_IQ2_XS:
            n_sub, sub_w, t_w = 16, 16, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0)
        elif qtype_id == TYPE_IQ2_XXS:
            n_sub, sub_w, t_w = 8, 32, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.25
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 4.0 - 0.5).clamp(0.0, 15.0)
        elif qtype_id == TYPE_IQ3_S:
            n_sub, sub_w, t_w = 8, 32, 4
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return 1.0 + 2.0 * lsv
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round((v - 1.0) * 0.5).clamp(0.0, 15.0)
        else:  # IQ3_XXS
            n_sub, sub_w, t_w = 8, 32, 8
            def _cf(lsv: torch.Tensor) -> torch.Tensor: return (0.5 + lsv) * 0.5
            def _inv_cf(v: torch.Tensor) -> torch.Tensor: return torch.round(v * 2.0 - 0.5).clamp(0.0, 15.0)
        n_tup = 256 // t_w
        tup_per_sub = sub_w // t_w

        # Precompute batched float64 H_tt^{-1} & Schur precision p_t ONCE per matrix (outside row_chunk & n_passes!)
        if use_exact_weff:
            total_tup = n_blk * n_tup
            B_f64 = (
                torch.diagonal(H_obj.reshape(total_tup, t_w, total_tup, t_w), dim1=0, dim2=2)
                .permute(2, 0, 1)
                .contiguous()
                .to(torch.float64)
            )
            B_f64 = 0.5 * (B_f64 + B_f64.transpose(-1, -2))
            eye_t64 = torch.eye(t_w, device=dev, dtype=torch.float64)
            L_tt, info_tt = torch.linalg.cholesky_ex(B_f64)
            bad = info_tt != 0
            if bool(bad.any().item()):
                diag_mean_t = B_f64.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-12)
                for mult in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                    if not bool(bad.any().item()):
                        break
                    B_try = B_f64[bad] + (mult * diag_mean_t[bad])[:, None, None] * eye_t64[None, :, :]
                    L_try, info_try = torch.linalg.cholesky_ex(B_try)
                    ok_sub = info_try == 0
                    if bool(ok_sub.any().item()):
                        good_idx = bad.nonzero(as_tuple=False).squeeze(-1)[ok_sub]
                        L_tt[good_idx] = L_try[ok_sub]
                        bad[good_idx] = False
                if bool(bad.any().item()):
                    d_fb = B_f64[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
                    L_tt[bad] = torch.diag_embed(d_fb.sqrt())
            H_inv_f64 = torch.cholesky_inverse(L_tt)
            H_inv_f64 = 0.5 * (H_inv_f64 + H_inv_f64.transpose(-1, -2))
            p_t_all = (1.0 / H_inv_f64.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)).float().reshape(n_blk, n_tup, t_w)
            H_tt_inv_f32 = H_inv_f64.float().reshape(n_blk, n_tup, t_w, t_w)
            del B_f64, L_tt, H_inv_f64

    for r0 in range(0, M_total, row_chunk):
        r1 = min(M_total, r0 + row_chunk)
        M = r1 - r0
        row_arange = torch.arange(M, device=dev)
        blks_np = raw_blocks_all[r0:r1].reshape(M * n_blk, bbytes)

        if W_bf_cross is not None and C_cross is not None and alpha_asym > 0.0:
            P = (W_bf[r0:r1].float() @ H_obj) + alpha_asym * (
                (W_bf_cross[r0:r1].float() @ C_cross.float()) - (W_bf[r0:r1].float() @ H_sym_raw)
            )
        else:
            P = W_bf[r0:r1].float() @ H_rhs

        if is_q4k:
            d = torch.from_numpy(np.ascontiguousarray(blks_np[:, 0:2]).view(np.float16).astype(np.float32).reshape(M, n_blk).copy()).to(dev)
            dmin = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:4]).view(np.float16).astype(np.float32).reshape(M, n_blk).copy()).to(dev)
            sc_raw, mn_raw = _q4k_scale_min_torch(torch.from_numpy(blks_np[:, 4:16].copy()).to(dev).to(torch.int32))
            sc = sc_raw.reshape(M, n_blk, 8)
            mn = mn_raw.reshape(M, n_blk, 8)
            qs_b = torch.from_numpy(blks_np[:, 16:144].copy()).to(dev).to(torch.int32).reshape(M * n_blk, 4, 1, 32)
            Q_u = ((qs_b >> tbl["s04"].reshape(1, 1, 2, 1)) & 0x0F).reshape(M, n_blk, 256).float()
            # Always initialize Q & R bit-exact from unpacked raw_init bytes (warm-start safe!)
            Q = (
                (d.unsqueeze(-1) * sc.repeat_interleave(32, dim=-1)) * Q_u
                - (dmin.unsqueeze(-1) * mn.repeat_interleave(32, dim=-1))
            ).reshape(M, K)
            R = P - Q @ H_obj

            for _ in range(n_passes):
                for b in blk_order:
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal()
                    Q_b_start = Q[:, c0:c1].clone()
                    R_b = R[:, c0:c1].clone()
                    d_b = d[:, b]
                    dm_b = dmin[:, b]
                    valid_d = d_b.abs() > 1e-12
                    valid_dm = dm_b.abs() > 1e-12
                    safe_d = torch.where(valid_d, d_b, torch.ones_like(d_b))
                    safe_dm = torch.where(valid_dm, dm_b, torch.ones_like(dm_b))

                    for s in range(8):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[ls0:ls1, ls0:ls1]
                        h_row_sum = H_bb[ls0:ls1, :].sum(dim=0)  # (256,)
                        denom_m = H_ss.sum()
                        valid_denom_m = denom_m > 1e-14

                        # (A1) 6-bit sub-scale sc[s] in [0..63] sweep
                        qs = Q_u[:, b, ls0:ls1]
                        qH = qs @ H_ss
                        denom_s = (qH * qs).sum(dim=-1)
                        r_dot_q = (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                        da_opt = torch.where(denom_s > 1e-14, r_dot_q / denom_s.clamp_min(1e-14), torch.zeros_like(denom_s))
                        a_old = d_b * sc[:, b, s]
                        sc_new = torch.where(valid_d, torch.round((a_old + da_opt) / safe_d).clamp(0.0, 63.0), sc[:, b, s])
                        da = d_b * (sc_new - sc[:, b, s])
                        dL_s = da.square() * denom_s - 2.0 * da * r_dot_q
                        acc_s = valid_d & (dL_s < -1e-12)
                        da_eff = torch.where(acc_s, da, torch.zeros_like(da))
                        sc[:, b, s] = torch.where(acc_s, sc_new, sc[:, b, s])
                        dq_s = da_eff[:, None] * qs
                        Q[:, c0 + ls0 : c0 + ls1].add_(dq_s)
                        R_b.addmm_(dq_s, H_bb[ls0:ls1, :], alpha=-1.0)

                        # (A2) 6-bit sub-min mn[s] in [0..63] sweep (dq = -dm * 1_s)
                        r_sum = R_b[:, ls0:ls1].sum(dim=-1)
                        dm_opt = torch.where(valid_denom_m, -r_sum / denom_m.clamp_min(1e-14), torch.zeros_like(r_sum))
                        m_old = dm_b * mn[:, b, s]
                        mn_new = torch.where(valid_dm, torch.round((m_old + dm_opt) / safe_dm).clamp(0.0, 63.0), mn[:, b, s])
                        dm_chg = dm_b * (mn_new - mn[:, b, s])
                        dL_m = dm_chg.square() * denom_m + 2.0 * dm_chg * r_sum
                        acc_m = valid_dm & valid_denom_m & (dL_m < -1e-12)
                        dm_eff = torch.where(acc_m, dm_chg, torch.zeros_like(dm_chg))
                        mn[:, b, s] = torch.where(acc_m, mn_new, mn[:, b, s])
                        Q[:, c0 + ls0 : c0 + ls1].add_(-dm_eff[:, None])
                        R_b.addr_(dm_eff, h_row_sum, alpha=1.0)

                        # (B) Branchless ZERO-SYNC 4-bit nibble q[ls0..ls1-1] in [0..15] Hessian-weighted CDQ
                        a_s = d_b * sc[:, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        h_ss_diag = h_bb_diag[ls0:ls1]
                        valid_h = h_ss_diag > 1e-14
                        inv_h_ss = torch.where(valid_h, 1.0 / h_ss_diag.clamp_min(1e-14), torch.zeros_like(h_ss_diag))
                        for k_loc in range(32):
                            j = ls0 + k_loc
                            h_jj = h_ss_diag[k_loc]
                            g_j = R_b[:, j]
                            q_old_int = Q_u[:, b, j]
                            q_new_int = torch.round(q_old_int + (g_j * inv_h_ss[k_loc]) * inv_a).clamp(0.0, 15.0)
                            dq_j = a_s * (q_new_int - q_old_int)
                            dL_j = dq_j.square() * h_jj - 2.0 * dq_j * g_j
                            acc_j = valid_a & valid_h[k_loc] & (dL_j < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            Q_u[:, b, j] = torch.where(acc_j, q_new_int, q_old_int)
                            Q[:, c0 + j].add_(dq_eff)
                            R_b.addr_(dq_eff, H_bb[j], alpha=-1.0)

                        # (C1) Re-polish sc[s] & mn[s] after 4-bit nibble updates
                        qs2 = Q_u[:, b, ls0:ls1]
                        qH2 = qs2 @ H_ss
                        denom_s2 = (qH2 * qs2).sum(dim=-1)
                        r_dot_q2 = (R_b[:, ls0:ls1] * qs2).sum(dim=-1)
                        da_opt2 = torch.where(denom_s2 > 1e-14, r_dot_q2 / denom_s2.clamp_min(1e-14), torch.zeros_like(denom_s2))
                        a_old2 = d_b * sc[:, b, s]
                        sc_new2 = torch.where(valid_d, torch.round((a_old2 + da_opt2) / safe_d).clamp(0.0, 63.0), sc[:, b, s])
                        da2 = d_b * (sc_new2 - sc[:, b, s])
                        dL_s2 = da2.square() * denom_s2 - 2.0 * da2 * r_dot_q2
                        acc_s2 = valid_d & (dL_s2 < -1e-12)
                        da_eff2 = torch.where(acc_s2, da2, torch.zeros_like(da2))
                        sc[:, b, s] = torch.where(acc_s2, sc_new2, sc[:, b, s])
                        dq_s2 = da_eff2[:, None] * qs2
                        Q[:, c0 + ls0 : c0 + ls1].add_(dq_s2)
                        R_b.addmm_(dq_s2, H_bb[ls0:ls1, :], alpha=-1.0)

                        r_sum2 = R_b[:, ls0:ls1].sum(dim=-1)
                        dm_opt2 = torch.where(valid_denom_m, -r_sum2 / denom_m.clamp_min(1e-14), torch.zeros_like(r_sum2))
                        m_old2 = dm_b * mn[:, b, s]
                        mn_new2 = torch.where(valid_dm, torch.round((m_old2 + dm_opt2) / safe_dm).clamp(0.0, 63.0), mn[:, b, s])
                        dm_chg2 = dm_b * (mn_new2 - mn[:, b, s])
                        dL_m2 = dm_chg2.square() * denom_m + 2.0 * dm_chg2 * r_sum2
                        acc_m2 = valid_dm & valid_denom_m & (dL_m2 < -1e-12)
                        dm_eff2 = torch.where(acc_m2, dm_chg2, torch.zeros_like(dm_chg2))
                        mn[:, b, s] = torch.where(acc_m2, mn_new2, mn[:, b, s])
                        Q[:, c0 + ls0 : c0 + ls1].add_(-dm_eff2[:, None])
                        R_b.addr_(dm_eff2, h_row_sum, alpha=1.0)

                    # (C2) Exact float64 2D (d, dmin) KKT non-negative polish evaluated in FP16 increment form!
                    U_pos = sc[:, b, :].repeat_interleave(32, dim=-1) * Q_u[:, b, :]
                    U_neg = -mn[:, b, :].repeat_interleave(32, dim=-1)
                    H_pos = U_pos @ H_bb
                    H_neg = U_neg @ H_bb
                    p11 = (H_pos * U_pos).sum(dim=-1).to(torch.float64)
                    p22 = (H_neg * U_neg).sum(dim=-1).to(torch.float64)
                    p12 = (H_pos * U_neg).sum(dim=-1).to(torch.float64)
                    r_pos = (R_b * U_pos).sum(dim=-1).to(torch.float64)
                    r_neg = (R_b * U_neg).sum(dim=-1).to(torch.float64)
                    d0_64 = d_b.to(torch.float64)
                    m0_64 = dm_b.to(torch.float64)
                    b1 = r_pos + d0_64 * p11 + m0_64 * p12
                    b2 = r_neg + d0_64 * p12 + m0_64 * p22
                    det2 = p11 * p22 - p12.square()
                    det_ok = det2 > 1e-14 * (p11 * p22).clamp_min(1e-12)
                    safe_det2 = torch.where(det_ok, det2, torch.ones_like(det2))
                    d_u = torch.where(det_ok, (p22 * b1 - p12 * b2) / safe_det2, torch.full_like(d0_64, -1.0))
                    m_u = torch.where(det_ok, (p11 * b2 - p12 * b1) / safe_det2, torch.full_like(m0_64, -1.0))
                    int_ok = det_ok & (d_u >= 0.0) & (m_u >= 0.0)

                    z64 = torch.zeros_like(d0_64)
                    d1 = torch.where(p11 > 1e-18, (b1 / p11.clamp_min(1e-18)).clamp(0.0, 65504.0), z64).to(torch.float16).to(torch.float64)
                    m2 = torch.where(p22 > 1e-18, (b2 / p22.clamp_min(1e-18)).clamp(0.0, 65504.0), z64).to(torch.float16).to(torch.float64)
                    d3 = d_u.clamp(0.0, 65504.0).to(torch.float16).to(torch.float64)
                    m3 = m_u.clamp(0.0, 65504.0).to(torch.float16).to(torch.float64)
                    d_1d = torch.where(p11 > 1e-18, (d0_64 + r_pos / p11.clamp_min(1e-18)).clamp(0.0, 65504.0), d0_64).to(torch.float16).to(torch.float64)
                    m_1d = torch.where(p22 > 1e-18, (m0_64 + r_neg / p22.clamp_min(1e-18)).clamp(0.0, 65504.0), m0_64).to(torch.float16).to(torch.float64)

                    d_cands = torch.stack([d0_64, z64, d1, z64, d3, d_1d, d0_64], dim=-1)
                    m_cands = torch.stack([m0_64, z64, z64, m2, m3, m0_64, m_1d], dim=-1)
                    dd_c = d_cands - d0_64[:, None]
                    dm_c = m_cands - m0_64[:, None]
                    dL_c = (
                        p11[:, None] * dd_c.square()
                        + 2.0 * p12[:, None] * dd_c * dm_c
                        + p22[:, None] * dm_c.square()
                        - 2.0 * r_pos[:, None] * dd_c
                        - 2.0 * r_neg[:, None] * dm_c
                    )
                    # Mask invalid interior candidate (index 4)
                    dL_c[:, 4] = torch.where(int_ok, dL_c[:, 4], torch.full_like(d0_64, float("inf")))
                    best_dL, best_k = dL_c.min(dim=-1)
                    acc_2d = best_dL < -1e-12
                    d_new = torch.where(acc_2d, d_cands[row_arange, best_k], d0_64).float()
                    m_new = torch.where(acc_2d, m_cands[row_arange, best_k], m0_64).float()
                    dd_eff = d_new - d_b
                    dm_eff = m_new - dm_b
                    d[:, b] = d_new
                    dmin[:, b] = m_new
                    Q[:, c0:c1].add_(dd_eff[:, None] * U_pos + dm_eff[:, None] * U_neg)

                    # ONE exact BLAS-3 global residual update per 256-col super-block!
                    dQ_blk = Q[:, c0:c1] - Q_b_start
                    R.addmm_(dQ_blk, H_obj[c0:c1, :], alpha=-1.0)

            Q_exact = (
                (d.unsqueeze(-1) * sc.repeat_interleave(32, dim=-1)) * Q_u
                - (dmin.unsqueeze(-1) * mn.repeat_interleave(32, dim=-1))
            ).reshape(M, K)
            Q_out[r0:r1] = Q_exact
            packed_chunks.append(
                np.ascontiguousarray(
                    pack_q4_k_bytes(
                        d.reshape(M * n_blk).cpu().numpy(),
                        dmin.reshape(M * n_blk).cpu().numpy(),
                        sc.reshape(M * n_blk, 8).to(torch.uint8).cpu().numpy(),
                        mn.reshape(M * n_blk, 8).to(torch.uint8).cpu().numpy(),
                        Q_u.reshape(M * n_blk, 256).to(torch.uint8).cpu().numpy(),
                    )
                ).reshape(-1)
            )
            continue

        d = torch.from_numpy(unpack_super_d(blks_np, qtype_id).copy()).to(dev).reshape(M, n_blk)

        if is_iq4:
            kvals = tbl["kvalues_iq4nl"]
            mids = 0.5 * (kvals[:-1] + kvals[1:])
            sh = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:4]).view(np.uint16).reshape(M * n_blk).copy()).to(dev).to(torch.int64)
            sl = torch.from_numpy(blks_np[:, 4:8].copy()).to(dev).to(torch.int64)
            sl_lo = sl & 0x0F
            sl_hi = (sl >> 4) & 0x0F
            sl8 = torch.stack([sl_lo, sl_hi], dim=-1).reshape(M * n_blk, 8)
            shifts_h = torch.arange(8, device=dev, dtype=torch.int64) * 2
            sh8 = (sh[:, None] >> shifts_h[None, :]) & 0x03
            ls = ((sl8 | (sh8 << 4)) - 32).reshape(M, n_blk, 8).float()  # [-32..31]
            qs_b = torch.from_numpy(blks_np[:, 8:136].copy()).to(dev).reshape(M * n_blk, 8, 16)
            qidx = torch.cat([qs_b & 0x0F, (qs_b >> 4) & 0x0F], dim=-1).reshape(M, n_blk, 256).to(torch.int64)
            Q_u = kvals[qidx]  # (M, n_blk, 256)
            # Always initialize Q & R bit-exact from unpacked raw_init bytes (warm-start safe, zero redundant GEMM!)
            Q = (d.unsqueeze(-1) * ls.repeat_interleave(32, dim=-1) * Q_u).reshape(M, K)
            R = P - Q @ H_obj

            for _ in range(n_passes):
                for b in blk_order:
                    c0, c1 = b * 256, (b + 1) * 256
                    H_bb = H_obj[c0:c1, c0:c1]
                    h_bb_diag = H_bb.diagonal()
                    Q_b_start = Q[:, c0:c1].clone()
                    R_b = R[:, c0:c1].clone()  # L2-cache resident (M, 256) lazy block residual!
                    for s in range(8):
                        ls0, ls1 = s * 32, (s + 1) * 32
                        H_ss = H_bb[ls0:ls1, ls0:ls1]
                        # (A) Sub-scale ls[s] sweep
                        qs = Q_u[:, b, ls0:ls1]
                        a_old = d[:, b] * ls[:, b, s]
                        qH = qs @ H_ss
                        denom = (qH * qs).sum(dim=-1)
                        r_no_s = R_b[:, ls0:ls1] + a_old[:, None] * qH
                        num = (r_no_s * qs).sum(dim=-1)
                        a_opt = torch.where(denom > 1e-14, num / denom.clamp_min(1e-14), a_old)
                        valid_d = d[:, b].abs() > 1e-12
                        ls_new = torch.where(valid_d, torch.round(a_opt / torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))).clamp(-32.0, 31.0), ls[:, b, s])
                        a_new = d[:, b] * ls_new
                        da = a_new - a_old
                        dL = da.square() * denom - 2.0 * da * (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                        acc = dL < -1e-12
                        da_eff = torch.where(acc, da, torch.zeros_like(da))
                        ls[:, b, s] = torch.where(acc, ls_new, ls[:, b, s])
                        dq = da_eff[:, None] * qs
                        Q[:, c0 + ls0 : c0 + ls1].add_(dq)
                        R_b.addmm_(dq, H_bb[ls0:ls1, :], alpha=-1.0)

                        # (B) Branchless ZERO-SYNC vectorized 16-level KVALUES_IQ4NL codeword qidx[ls0..ls1-1] CDQ
                        a_s = d[:, b] * ls[:, b, s]
                        valid_a = a_s.abs() > 1e-12
                        inv_a = torch.where(valid_a, 1.0 / torch.where(valid_a, a_s, torch.ones_like(a_s)), torch.zeros_like(a_s))
                        h_ss_diag = h_bb_diag[ls0:ls1]
                        valid_h = h_ss_diag > 1e-14
                        inv_h_ss = torch.where(valid_h, 1.0 / h_ss_diag.clamp_min(1e-14), torch.zeros_like(h_ss_diag))
                        for k_loc in range(32):
                            j = ls0 + k_loc
                            h_jj = h_ss_diag[k_loc]
                            g_j = R_b[:, j]
                            u_old = Q_u[:, b, j]
                            q_old = a_s * u_old
                            u_opt = (q_old + g_j * inv_h_ss[k_loc]) * inv_a
                            idx_new = torch.bucketize(u_opt, mids)
                            u_new = kvals[idx_new]
                            dq_j = a_s * (u_new - u_old)
                            dL_j = dq_j.square() * h_jj - 2.0 * dq_j * g_j
                            acc_j = valid_a & valid_h[k_loc] & (dL_j < -1e-12)
                            dq_eff = torch.where(acc_j, dq_j, torch.zeros_like(dq_j))
                            qidx[:, b, j] = torch.where(acc_j, idx_new, qidx[:, b, j])
                            Q_u[:, b, j] = torch.where(acc_j, u_new, u_old)
                            Q[:, c0 + j].add_(dq_eff)
                            R_b.addr_(dq_eff, H_bb[j], alpha=-1.0)

                        # (C1) Quick re-polish ls[s] after codeword updates
                        qs2 = Q_u[:, b, ls0:ls1]
                        a_old2 = d[:, b] * ls[:, b, s]
                        qH2 = qs2 @ H_ss
                        denom2 = (qH2 * qs2).sum(dim=-1)
                        r_no_s2 = R_b[:, ls0:ls1] + a_old2[:, None] * qH2
                        num2 = (r_no_s2 * qs2).sum(dim=-1)
                        a_opt2 = torch.where(denom2 > 1e-14, num2 / denom2.clamp_min(1e-14), a_old2)
                        ls_new2 = torch.where(valid_d, torch.round(a_opt2 / torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))).clamp(-32.0, 31.0), ls[:, b, s])
                        a_new2 = d[:, b] * ls_new2
                        da2 = a_new2 - a_old2
                        dL2 = da2.square() * denom2 - 2.0 * da2 * (R_b[:, ls0:ls1] * qs2).sum(dim=-1)
                        acc2 = dL2 < -1e-12
                        da_eff2 = torch.where(acc2, da2, torch.zeros_like(da2))
                        ls[:, b, s] = torch.where(acc2, ls_new2, ls[:, b, s])
                        dq2 = da_eff2[:, None] * qs2
                        Q[:, c0 + ls0 : c0 + ls1].add_(dq2)
                        R_b.addmm_(dq2, H_bb[ls0:ls1, :], alpha=-1.0)
                    U_b = ls[:, b, :].repeat_interleave(32, dim=-1) * Q_u[:, b, :]
                    UH = U_b @ H_bb
                    denom_d = (UH * U_b).sum(dim=-1)
                    r_no_b = R_b + d[:, b : b + 1] * UH
                    num_d = (r_no_b * U_b).sum(dim=-1)
                    d_new = torch.where(denom_d > 1e-14, num_d / denom_d.clamp_min(1e-14), d[:, b]).clamp(-65504.0, 65504.0).to(torch.float16).float()
                    dd = d_new - d[:, b]
                    dL_d = dd.square() * denom_d - 2.0 * dd * (R_b * U_b).sum(dim=-1)
                    acc_d = dL_d < -1e-12
                    dd_eff = torch.where(acc_d, dd, torch.zeros_like(dd))
                    d[:, b] = torch.where(acc_d, d_new, d[:, b])
                    dq = dd_eff[:, None] * U_b
                    Q[:, c0:c1].add_(dq)
                    # ONE exact BLAS-3 global residual update per 256-col super-block!
                    dQ_blk = Q[:, c0:c1] - Q_b_start
                    R.addmm_(dQ_blk, H_obj[c0:c1, :], alpha=-1.0)

            Q_exact = (d.unsqueeze(-1) * ls.repeat_interleave(32, dim=-1) * Q_u).reshape(M, K)
            Q_out[r0:r1] = Q_exact
            packed_chunks.append(
                np.ascontiguousarray(
                    pack_iq4_xs_bytes(
                        d.reshape(M * n_blk).cpu().numpy(),
                        ls.reshape(M * n_blk, 8).to(torch.int8).cpu().numpy(),
                        qidx.reshape(M * n_blk, 256).to(torch.uint8).cpu().numpy(),
                    )
                ).reshape(-1)
            )
            continue

        # Unpack exact IQ2/IQ3 (ls, g_arr, s_arr/s_neg_arr) from raw_init bytes
        if qtype_id == TYPE_IQ2_S:
            gl = torch.from_numpy(blks_np[:, 2:34].copy()).to(dev).to(torch.int32)
            qh = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev).to(torch.int32)
            qh32 = torch.stack([qh & 3, (qh >> 2) & 3, (qh >> 4) & 3, (qh >> 6) & 3], dim=-1).reshape(M * n_blk, 32)
            g_arr = (gl | (qh32 << 8)).reshape(M, n_blk, 32)
            sb = torch.from_numpy(blks_np[:, 34:66].copy()).to(dev).reshape(M, n_blk, 32)
            s_neg_arr = ((sb.unsqueeze(-1) >> tbl["s07_u8"]) & 1).bool()  # (M, n_blk, 32, 8)
            sc = torch.from_numpy(blks_np[:, 74:82].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 16).float()
            Q_u = (grid[g_arr] * torch.where(s_neg_arr, -1.0, 1.0)).reshape(M, n_blk, 256)
        elif qtype_id == TYPE_IQ2_XS:
            qs16 = torch.from_numpy(np.ascontiguousarray(blks_np[:, 2:66]).view(np.uint16).reshape(M, n_blk, 32).copy()).to(dev).to(torch.int32)
            g_arr = qs16 & 0x1FF
            s_arr = ((qs16 >> 9) & 0x7F).to(torch.uint8)
            sc = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 16).float()
            Q_u = (grid[g_arr] * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)
        elif qtype_id == TYPE_IQ2_XXS:
            qs = torch.from_numpy(blks_np[:, 2:66].copy()).reshape(M * n_blk, 8, 8)
            g_arr = qs[:, :, 0:4].to(dev).to(torch.int32).reshape(M, n_blk, 32)
            hi = qs[:, :, 4:8].contiguous().view(torch.int32).squeeze(-1).to(dev).to(torch.int64) & 0xFFFFFFFF
            s_arr = torch.stack([hi & 0x7F, (hi >> 7) & 0x7F, (hi >> 14) & 0x7F, (hi >> 21) & 0x7F], dim=-1).reshape(M, n_blk, 32).to(torch.uint8)
            ls = ((hi >> 28) & 0xF).reshape(M, n_blk, 8).float()
            Q_u = (grid[g_arr] * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)
        elif qtype_id == TYPE_IQ3_S:
            gl = torch.from_numpy(blks_np[:, 2:66].copy()).to(dev).to(torch.int32)
            qh = torch.from_numpy(blks_np[:, 66:74].copy()).to(dev).to(torch.int32)
            qh64 = ((qh.unsqueeze(-1) >> torch.arange(8, device=dev, dtype=torch.int32)) & 1).reshape(M * n_blk, 64)
            g_arr = (gl | (qh64 << 8)).reshape(M, n_blk, 64)
            sb = torch.from_numpy(blks_np[:, 74:106].copy()).to(dev).reshape(M, n_blk, 32)
            s_neg_arr = ((sb.unsqueeze(-1) >> tbl["s07_u8"]) & 1).bool().reshape(M, n_blk, 64, 4)
            sc = torch.from_numpy(blks_np[:, 106:110].copy()).to(dev)
            ls = torch.stack([sc & 0x0F, sc >> 4], dim=-1).reshape(M, n_blk, 8).float()
            Q_u = (grid[g_arr] * torch.where(s_neg_arr, -1.0, 1.0)).reshape(M, n_blk, 256)
        else:  # IQ3_XXS
            g_arr = torch.from_numpy(blks_np[:, 2:66].copy()).to(dev).to(torch.int32).reshape(M, n_blk, 64)
            sc32 = torch.from_numpy(blks_np[:, 66:98].copy()).reshape(M * n_blk, 8, 4).contiguous().view(torch.int32).squeeze(-1).to(dev).to(torch.int64) & 0xFFFFFFFF
            s_arr = torch.stack([sc32 & 0x7F, (sc32 >> 7) & 0x7F, (sc32 >> 14) & 0x7F, (sc32 >> 21) & 0x7F], dim=-1).reshape(M, n_blk, 32).to(torch.uint8)
            ls = ((sc32 >> 28) & 0xF).reshape(M, n_blk, 8).float()
            g_pair = g_arr.reshape(M, n_blk, 32, 2)
            Q_u = (torch.cat([grid[g_pair[:, :, :, 0]], grid[g_pair[:, :, :, 1]]], dim=-1) * ksigns_pm1[s_arr.long()]).reshape(M, n_blk, 256)

        # Compute Q and R ONCE bit-exact from unpacked raw_init fields (guards zero-d & warm-start!)
        Q = (d.unsqueeze(-1) * _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u).reshape(M, K)
        R = P - Q @ H_obj

        for _ in range(n_passes):
            for b in blk_order:
                c0, c1 = b * 256, (b + 1) * 256
                H_bb = H_obj[c0:c1, c0:c1]
                Q_b_start = Q[:, c0:c1].clone()
                R_b = R[:, c0:c1].clone()  # Exact L2-cache resident (M, 256) block residual (40x less HBM traffic!)

                # Step A: Exact global-H sub-scale ls[0..n_sub-1] coordinate sweep
                for s in range(n_sub):
                    ls0, ls1 = s * sub_w, (s + 1) * sub_w
                    H_ss = H_bb[ls0:ls1, ls0:ls1]
                    qs = Q_u[:, b, ls0:ls1]
                    a_old = d[:, b] * _cf(ls[:, b, s])
                    qH = qs @ H_ss
                    denom = (qH * qs).sum(dim=-1)
                    r_no_s = R_b[:, ls0:ls1] + a_old[:, None] * qH
                    num = (r_no_s * qs).sum(dim=-1)
                    a_opt_raw = torch.where(denom > 1e-14, num / denom.clamp_min(1e-14), a_old)
                    valid_d = d[:, b].abs() > 1e-12
                    safe_d = torch.where(valid_d, d[:, b], torch.ones_like(d[:, b]))
                    ratio_opt = (a_opt_raw / safe_d).clamp_min(0.0)
                    ls_new = torch.where(valid_d, _inv_cf(ratio_opt), ls[:, b, s])
                    a_new = d[:, b] * _cf(ls_new)
                    da = a_new - a_old
                    dL = da.square() * denom - 2.0 * da * (R_b[:, ls0:ls1] * qs).sum(dim=-1)
                    acc = dL < -1e-12
                    da_eff = torch.where(acc, da, torch.zeros_like(da))
                    ls[:, b, s] = torch.where(acc, ls_new, ls[:, b, s])
                    dq = da_eff[:, None] * qs
                    Q[:, c0 + ls0 : c0 + ls1].add_(dq)
                    R_b.addmm_(dq, H_bb[ls0:ls1, :], alpha=-1.0)

                # Step B: Exact Full-H_tt (8x8 / 4x4) Block-Newton FIX_P Top-K Tuple Coordinate Sweep
                db_all = (d[:, b : b + 1] * _cf(ls[:, b, :])).repeat_interleave(tup_per_sub, dim=-1)
                for t in range(n_tup):
                    lt0, lt1 = t * t_w, (t + 1) * t_w
                    ts, te = c0 + lt0, c0 + lt1
                    H_tt = H_bb[lt0:lt1, lt0:lt1]
                    h_t = H_tt.diagonal().clamp_min(1e-12)
                    db = db_all[:, t]
                    valid_db = db.abs() > 1e-12
                    q_old = Q[:, ts:te]
                    c_t = R_b[:, lt0:lt1] + q_old @ H_tt
                    if use_exact_weff:
                        w_eff = c_t @ H_tt_inv_f32[b, t]
                        w_wt = p_t_all[b, t]
                    else:
                        w_eff = c_t / h_t[None, :]
                        w_wt = h_t
                    cur_val = ((q_old @ H_tt) * q_old).sum(dim=-1) - 2.0 * (q_old * c_t).sum(dim=-1)

                    if qtype_id in (TYPE_IQ2_S, TYPE_IQ3_S):
                        h_gn2 = g2 @ w_wt
                        db_a = db.abs().clamp_min(1e-12)
                        dot = (w_eff.abs() * w_wt[None, :]) @ grid.T
                        diag_sc = db_a.square()[:, None] * h_gn2[None, :] - 2.0 * db_a[:, None] * dot
                        k_c = min(eff_top_k, grid.shape[0])
                        top_idx = torch.topk(diag_sc, k=k_c, dim=-1, largest=False).indices
                        s_neg_c = (w_eff < 0.0) ^ (db[:, None] < 0.0)
                        sgn = torch.where(s_neg_c, -1.0, 1.0)
                        cand_u = grid[top_idx] * sgn[:, None, :]
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g = top_idx[row_arange, best_k].to(torch.int32)
                        best_u = cand_u[row_arange, best_k]
                        best_q = cand_q[row_arange, best_k]
                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, t] = torch.where(acc, best_g, g_arr[:, b, t])
                        s_neg_arr[:, b, t] = torch.where(acc[:, None], s_neg_c, s_neg_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                    elif qtype_id in (TYPE_IQ2_XXS, TYPE_IQ2_XS):
                        w_pos = torch.where(db[:, None] >= 0.0, w_eff, -w_eff)
                        neg = w_pos < 0.0
                        odd = (neg.sum(dim=1) & 1).bool()
                        h_gn2 = g2 @ w_wt
                        db_a = db.abs().clamp_min(1e-12)
                        abs_h = w_pos.abs() * w_wt[None, :]
                        dot = abs_h @ grid.T
                        sc_e = db_a.square()[:, None] * h_gn2[None, :] - 2.0 * db_a[:, None] * dot
                        min_raw, min_j = (abs_h[:, None, :] * grid[None, :, :]).min(dim=-1)
                        sc_eff = torch.where(odd[:, None], sc_e + (4.0 * db_a)[:, None] * min_raw, sc_e)
                        k_c = min(eff_top_k, grid.shape[0])
                        top_idx = torch.topk(sc_eff, k=k_c, dim=-1, largest=False).indices
                        flip_j = min_j.gather(1, top_idx)
                        neg_c = neg[:, None, :].expand(M, k_c, 8).clone()
                        flip_m = torch.zeros((M, k_c, 8), device=dev, dtype=torch.bool)
                        flip_m.scatter_(2, flip_j[:, :, None], odd[:, None, None].expand(M, k_c, 1))
                        final_neg_c = neg_c ^ flip_m
                        cand_u = grid[top_idx] * torch.where(final_neg_c, -1.0, 1.0)
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g = top_idx[row_arange, best_k].to(torch.int32)
                        best_neg = final_neg_c[row_arange, best_k]
                        best_sidx = mask_to_sidx[(best_neg.long() * bit_w_8).sum(dim=1)].to(torch.uint8)
                        best_u = grid[best_g] * ksigns_pm1[best_sidx.long()]
                        best_q = db[:, None] * best_u
                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, t] = torch.where(acc, best_g, g_arr[:, b, t])
                        s_arr[:, b, t] = torch.where(acc, best_sidx, s_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                    else:  # IQ3_XXS: exact (k4*k4) parity-valid 8D (4+4) candidates under full 8x8 H_tt (ZERO CPU-GPU syncs!)
                        w_pos = torch.where(db[:, None] >= 0.0, w_eff, -w_eff)
                        neg = w_pos < 0.0
                        odd = (neg.sum(dim=1) & 1).bool()
                        db_a = db.abs().clamp_min(1e-12)
                        n_cand = k4 * k4
                        kh = k4 // 2
                        n_half = kh * k4
                        ev_idx, od_idx, od_j = [], [], []
                        for a in (0, 1):
                            ya = w_pos[:, 4 * a : 4 * a + 4].abs()
                            ha = w_wt[4 * a : 4 * a + 4]
                            h_gn2 = g2 @ ha
                            ya_h = ya * ha[None, :]
                            dot = ya_h @ grid.T
                            sc_e = db_a.square()[:, None] * h_gn2[None, :] - 2.0 * db_a[:, None] * dot
                            _, ei = torch.topk(sc_e, k=k4, dim=-1, largest=False)
                            ev_idx.append(ei)
                            min_raw, mj = (ya_h[:, None, :] * grid[None, :, :]).min(dim=-1)
                            sc_o = sc_e + (4.0 * db_a)[:, None] * min_raw
                            _, oi_k = torch.topk(sc_o, k=kh, dim=-1, largest=False)
                            od_idx.append(oi_k)
                            od_j.append(mj.gather(1, oi_k))

                        g0_ev = ev_idx[0][:, :, None].expand(M, k4, k4).reshape(M, n_cand)
                        g1_ev = ev_idx[1][:, None, :].expand(M, k4, k4).reshape(M, n_cand)
                        g0_o0 = od_idx[0][:, :, None].expand(M, kh, k4).reshape(M, n_half)
                        g1_o0 = ev_idx[1][:, None, :].expand(M, kh, k4).reshape(M, n_half)
                        fj_o0 = od_j[0][:, :, None].expand(M, kh, k4).reshape(M, n_half)
                        g0_o1 = ev_idx[0][:, :, None].expand(M, k4, kh).reshape(M, n_half)
                        g1_o1 = od_idx[1][:, None, :].expand(M, k4, kh).reshape(M, n_half)
                        fj_o1 = (od_j[1][:, None, :] + 4).expand(M, k4, kh).reshape(M, n_half)

                        g0_c = torch.where(odd[:, None], torch.cat([g0_o0, g0_o1], dim=1), g0_ev)
                        g1_c = torch.where(odd[:, None], torch.cat([g1_o0, g1_o1], dim=1), g1_ev)
                        fj_od = torch.cat([fj_o0, fj_o1], dim=1)
                        neg_c = neg[:, None, :].expand(M, n_cand, 8).clone()
                        flip_m = torch.zeros((M, n_cand, 8), device=dev, dtype=torch.bool)
                        flip_m.scatter_(2, fj_od[:, :, None], odd[:, None, None].expand(M, n_cand, 1))
                        final_neg_c = neg_c ^ flip_m
                        cand_u = torch.cat([grid[g0_c], grid[g1_c]], dim=-1) * torch.where(final_neg_c, -1.0, 1.0)
                        cand_q = db[:, None, None] * cand_u
                        cand_val = (torch.einsum("mkj,jl->mkl", cand_q, H_tt) * cand_q).sum(dim=-1) - 2.0 * (cand_q * c_t[:, None, :]).sum(dim=-1)
                        best_val, best_k = cand_val.min(dim=-1)
                        best_g0 = g0_c[row_arange, best_k].to(torch.int32)
                        best_g1 = g1_c[row_arange, best_k].to(torch.int32)
                        best_neg = final_neg_c[row_arange, best_k]
                        best_sidx = mask_to_sidx[(best_neg.long() * bit_w_8).sum(dim=1)].to(torch.uint8)
                        best_u = torch.cat([grid[best_g0], grid[best_g1]], dim=-1) * ksigns_pm1[best_sidx.long()]
                        best_q = db[:, None] * best_u
                        acc = valid_db & (best_val < cur_val - 1e-12)
                        g_arr[:, b, 2 * t] = torch.where(acc, best_g0, g_arr[:, b, 2 * t])
                        g_arr[:, b, 2 * t + 1] = torch.where(acc, best_g1, g_arr[:, b, 2 * t + 1])
                        s_arr[:, b, t] = torch.where(acc, best_sidx, s_arr[:, b, t])
                        dq = torch.where(acc[:, None], best_q - q_old, torch.zeros_like(q_old))
                        Q_u[:, b, lt0:lt1] = torch.where(acc[:, None], best_u, Q_u[:, b, lt0:lt1])
                        Q[:, ts:te].add_(dq)
                        R_b.addmm_(dq, H_bb[lt0:lt1, :], alpha=-1.0)

                # Step C: Exact global-H FP16 super-scale d polish (ZERO CPU-GPU sync!)
                U_b = _cf(ls[:, b, :]).repeat_interleave(sub_w, dim=-1) * Q_u[:, b, :]
                UH = U_b @ H_bb
                denom_d = (UH * U_b).sum(dim=-1)
                r_no_b = R_b + d[:, b : b + 1] * UH
                num_d = (r_no_b * U_b).sum(dim=-1)
                d_new = torch.where(denom_d > 1e-14, num_d / denom_d.clamp_min(1e-14), d[:, b]).clamp(-65504.0, 65504.0).to(torch.float16).float()
                dd = d_new - d[:, b]
                dL_d = dd.square() * denom_d - 2.0 * dd * (R_b * U_b).sum(dim=-1)
                acc_d = dL_d < -1e-12
                dd_eff = torch.where(acc_d, dd, torch.zeros_like(dd))
                d[:, b] = torch.where(acc_d, d_new, d[:, b])
                dq = dd_eff[:, None] * U_b
                Q[:, c0:c1].add_(dq)

                # ONE exact BLAS-3 global residual update per 256-col super-block!
                dQ_blk = Q[:, c0:c1] - Q_b_start
                R.addmm_(dQ_blk, H_obj[c0:c1, :], alpha=-1.0)

        # Bit-exact repack of refined (d, ls, g_arr, s_arr/s_neg_arr)
        Q_exact = (d.unsqueeze(-1) * _cf(ls).repeat_interleave(sub_w, dim=-1) * Q_u).reshape(M, K)
        Q_out[r0:r1] = Q_exact
        d_c = d.reshape(M * n_blk).cpu().numpy()
        ls_c = ls.reshape(M * n_blk, n_sub).to(torch.uint8).cpu().numpy()
        g_c = g_arr.reshape(M * n_blk, -1).cpu().numpy()
        if qtype_id == TYPE_IQ2_S:
            s_c = (s_neg_arr.to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8).reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq2_s_bytes(d_c, ls_c, g_c, s_c)
        elif qtype_id == TYPE_IQ3_S:
            s_c = (s_neg_arr.reshape(M, n_blk, 32, 8).to(torch.uint8) << tbl["s07_u8"]).sum(dim=-1).to(torch.uint8).reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq3_s_bytes(d_c, ls_c, g_c, s_c)
        elif qtype_id == TYPE_IQ2_XS:
            s_c = s_arr.reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq2_xs_bytes(d_c, ls_c, g_c, s_c)
        elif qtype_id == TYPE_IQ2_XXS:
            s_c = s_arr.reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq2_xxs_bytes(d_c, ls_c, g_c, s_c)
        else:  # IQ3_XXS
            s_c = s_arr.reshape(M * n_blk, 32).cpu().numpy()
            chunk_packed = pack_iq3_xxs_bytes(d_c, ls_c, g_c, s_c)
        packed_chunks.append(np.ascontiguousarray(chunk_packed).reshape(-1))

    packed_out = np.concatenate(packed_chunks) if len(packed_chunks) > 1 else packed_chunks[0]
    return packed_out, Q_out


# ---------------------------------------------------------------------------
# 4. Damped QEP Target Solver (Theorem 6a) & AWQ Cauchy-Schwarz Gauge (Theorem 6e)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_qep_target(
    W: torch.Tensor,
    H_q: torch.Tensor,
    C_cross: torch.Tensor,
    alpha_qep: float = 0.5,
    damp_frac: float = 0.015,
    max_rel_shift: float = 0.30,
) -> Tuple[torch.Tensor, float]:
    """Compute damped QEP target W* = W + alpha * W (C_cross - H_q) (H_q + lam I)^{-1}.

    Here H_q = (1/N) X_q^T X_q, C_cross = (1/N) X_bf16^T X_q.
    Enforces relative spectral shift cap `max_rel_shift` so ill-conditioned layers never explode.
    Returns (W_target_f32, effective_alpha).
    """
    Wf = W.float()
    if alpha_qep <= 0.0:
        return Wf, 0.0
    d_in = H_q.shape[0]
    dev = H_q.device
    Hq_sym = 0.5 * (H_q.float() + H_q.float().T)
    mean_d = float(Hq_sym.diagonal().clamp_min(1e-8).mean().item())
    eye = torch.eye(d_in, device=dev, dtype=torch.float32)

    # Solve (H_q + lam I) X_sol = (C_cross - H_q)^T  =>  Delta_W = W @ X_sol^T
    rhs = (C_cross.float() - Hq_sym).T  # (d_in, d_in)
    sol = None
    for mult in (1.0, 2.0, 5.0, 15.0):
        try:
            L = torch.linalg.cholesky(Hq_sym + (damp_frac * mult * mean_d) * eye)
            sol = torch.cholesky_solve(rhs, L)  # (d_in, d_in)
            break
        except RuntimeError:
            continue
    if sol is None:
        return Wf, 0.0

    delta_w = Wf @ sol.T
    if not torch.isfinite(delta_w).all():
        return Wf, 0.0
    w_norm = float(Wf.norm().clamp_min(1e-12).item())
    d_norm = float(delta_w.norm().item())
    eff_alpha = alpha_qep
    if eff_alpha * d_norm > max_rel_shift * w_norm:
        eff_alpha = (max_rel_shift * w_norm) / max(d_norm, 1e-12)
    return Wf + eff_alpha * delta_w, float(eff_alpha)


@torch.no_grad()
def compute_awq_gauge(
    a_rms: torch.Tensor,
    w_rms: torch.Tensor,
    gamma: float,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> torch.Tensor:
    """Exact Cauchy-Schwarz AWQ channel gauge s_j = clip(norm((a_j / w_j)^gamma), [s_min, s_max])."""
    if gamma <= 0.0:
        return torch.ones_like(a_rms, dtype=torch.float32)
    ratio = (a_rms.float().clamp_min(1e-6) / w_rms.float().clamp_min(1e-6)).pow(gamma)
    med = ratio.median().clamp_min(1e-6)
    return (ratio / med).clamp(s_min, s_max)


# ---------------------------------------------------------------------------
# 5. Exact KKT Convex-Hull Knapsack Allocator (Theorems 6c + 6d)
# ---------------------------------------------------------------------------

def solve_kkt_knapsack(
    candidates: Mapping[str, List[Tuple[int, int, float]]],
    budget_bytes: int,
    locked: Optional[Mapping[str, int]] = None,
) -> Tuple[Dict[str, int], int, float]:
    """Exact convex-hull marginal distortion-per-byte KKT knapsack allocator.

    `candidates[name]` = list of `(qtype_id, n_bytes, distortion)` sorted arbitrarily.
    `locked[name]` = optional forced `qtype_id`.
    Returns `(chosen_qtype_by_name, total_bytes, total_distortion)`.
    """
    locked = locked or {}
    # 1. Build lower convex hull of (bytes, distortion) for each free tensor
    hulls: Dict[str, List[Tuple[int, int, float]]] = {}
    chosen: Dict[str, int] = {}
    cur_idx: Dict[str, int] = {}
    total_b = 0
    total_d = 0.0

    for name, opts in candidates.items():
        if name in locked:
            q_lock = locked[name]
            matched = [o for o in opts if o[0] == q_lock]
            assert matched, f"Locked qtype {q_lock} missing in candidates for {name}"
            q, b, d = matched[0]
            chosen[name] = q
            total_b += b
            total_d += d
            continue

        # Sort by bytes ascending; keep strictly decreasing distortion (Pareto frontier)
        s_opts = sorted(opts, key=lambda x: (x[1], x[2]))
        pareto: List[Tuple[int, int, float]] = []
        for q, b, d in s_opts:
            if not pareto:
                pareto.append((q, b, d))
            elif b == pareto[-1][1]:
                if d < pareto[-1][2]:
                    pareto[-1] = (q, b, d)
            elif d < pareto[-1][2]:
                pareto.append((q, b, d))

        # Lower convex hull: slopes (d_prev - d_cur) / (b_cur - b_prev) must be strictly decreasing
        hull: List[Tuple[int, int, float]] = []
        for pt in pareto:
            while len(hull) >= 2:
                _, b0, d0 = hull[-2]
                _, b1, d1 = hull[-1]
                _, b2, d2 = pt
                # slope(0->1) <= slope(1->2) => pt1 is above chord, pop it!
                if (d0 - d1) * (b2 - b1) <= (d1 - d2) * (b1 - b0):
                    hull.pop()
                else:
                    break
            hull.append(pt)

        hulls[name] = hull
        cur_idx[name] = 0
        chosen[name] = hull[0][0]
        total_b += hull[0][1]
        total_d += hull[0][2]

    # 2. Greedy exact KKT ascent by steepest marginal slope (-dD / dB)
    import heapq
    heap: List[Tuple[float, str, int]] = []
    for name, hull in hulls.items():
        if len(hull) > 1:
            _, b0, d0 = hull[0]
            _, b1, d1 = hull[1]
            slope = (d0 - d1) / max(1, b1 - b0)
            heapq.heappush(heap, (-slope, name, 1))

    while heap:
        neg_slope, name, nxt = heapq.heappop(heap)
        hull = hulls[name]
        cur = cur_idx[name]
        if nxt != cur + 1:
            continue
        q_new, b_new, d_new = hull[nxt]
        _, b_old, d_old = hull[cur]
        delta_b = b_new - b_old
        if total_b + delta_b <= budget_bytes:
            total_b += delta_b
            total_d += d_new - d_old
            cur_idx[name] = nxt
            chosen[name] = q_new
            if nxt + 1 < len(hull):
                _, b2, d2 = hull[nxt + 1]
                sl2 = (d_new - d2) / max(1, b2 - b_new)
                heapq.heappush(heap, (-sl2, name, nxt + 1))

    # 3. Tight greedy fill pass over non-hull intermediate candidates if residual bytes remain
    rem = budget_bytes - total_b
    if rem > 0:
        for _ in range(40):
            best_gain = 0.0
            best_move = None
            for name, opts in candidates.items():
                if name in locked:
                    continue
                q_cur = chosen[name]
                cur_entry = next(o for o in opts if o[0] == q_cur)
                for q2, b2, d2 in opts:
                    db = b2 - cur_entry[1]
                    dd = cur_entry[2] - d2
                    if 0 < db <= rem and dd > best_gain:
                        best_gain = dd
                        best_move = (name, q2, db, dd)
            if best_move is None:
                break
            nm, q2, db, dd = best_move
            chosen[nm] = q2
            total_b += db
            total_d -= dd
            rem -= db

    return chosen, total_b, total_d


# ---------------------------------------------------------------------------
# 6. Bit-Exact Binary Mixed-Precision GGUF Assembler (Zero Metadata Loss!)
# ---------------------------------------------------------------------------

def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _skip_kv_val(f: BinaryIO, vtype: int) -> None:
    smap = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 8:
        n = _read_u64(f)
        f.seek(n, 1)
    elif vtype == 9:
        et = _read_u32(f)
        cnt = _read_u64(f)
        if et in smap:
            f.seek(cnt * smap[et], 1)
        elif et == 8:
            for _ in range(cnt):
                n = _read_u64(f)
                f.seek(n, 1)
        else:
            for _ in range(cnt):
                _skip_kv_val(f, et)
    else:
        f.seek(smap[vtype], 1)


def _patch_kv_prefix_file_type(kv_prefix_bytes: bytes, file_type: int) -> bytes:
    """In-place patch of uint32 'general.file_type' inside GGUF KV prefix without changing byte length."""
    ft_u32 = int(file_type)
    if not (0 <= ft_u32 <= 0xFFFFFFFF):
        raise ValueError(f"patch_file_type={file_type} out of uint32 range [0, 2^32-1]")
    bio = io.BytesIO(kv_prefix_bytes)
    magic = bio.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in kv_prefix_bytes: {magic!r}")
    version = _read_u32(bio)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version in kv_prefix_bytes: {version}")
    _ = _read_u64(bio)  # n_tensors
    n_kv = _read_u64(bio)
    val_off: Optional[int] = None
    found_vtype: Optional[int] = None
    for _ in range(n_kv):
        klen = _read_u64(bio)
        kbytes = bio.read(klen)
        vtype = _read_u32(bio)
        if kbytes == b"general.file_type":
            found_vtype = vtype
            val_off = bio.tell()
            break
        _skip_kv_val(bio, vtype)
    if val_off is None:
        raise ValueError("Key 'general.file_type' not found in GGUF KV prefix")
    if found_vtype != 4:  # GGUFValueType.UINT32 == 4
        raise ValueError(f"Key 'general.file_type' has GGUF vtype={found_vtype}, expected UINT32 (4)")
    if val_off + 4 > len(kv_prefix_bytes):
        raise ValueError("Truncated 'general.file_type' value in GGUF KV prefix")
    buf = bytearray(kv_prefix_bytes)
    struct.pack_into("<I", buf, val_off, ft_u32)
    assert len(buf) == len(kv_prefix_bytes)
    return bytes(buf)


def assemble_mixed_gguf(
    template_gguf: Path,
    dst_gguf: Path,
    tensor_providers: Mapping[str, Tuple[int, Any]],
    patch_file_type: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble a 100% stock-compatible mixed-precision GGUF preserving exact template KV metadata.

    `tensor_providers[name]` = `(qtype_id, source)` where `source` is either:
      - `bytes` / `np.ndarray` (uint8 raw bytes of exact expected length), OR
      - `(Path, data_offset, n_bytes)` tuple for streaming zero-RAM copy from a candidate GGUF!
    Any tensor omitted from `tensor_providers` is streamed verbatim from `template_gguf`.
    When `patch_file_type` is provided, patches the 4-byte uint32 `general.file_type` value in-place
    inside the KV prefix without altering prefix length or any tensor offsets.
    """
    kv, tmpl_tensors = read_gguf_index(template_gguf)
    align = int(kv.get("general.alignment", 32))

    # Locate exact byte end of KV metadata section in template_gguf (preserving all KV verbatim!)
    tensor_order: List[Tuple[str, Tuple[int, ...]]] = []
    with open(template_gguf, "rb") as ft:
        magic = ft.read(4)
        assert magic == b"GGUF"
        version = _read_u32(ft)
        n_tensors = _read_u64(ft)
        n_kv = _read_u64(ft)
        for _ in range(n_kv):
            klen = _read_u64(ft)
            ft.seek(klen, 1)
            vtype = _read_u32(ft)
            _skip_kv_val(ft, vtype)
        kv_end = ft.tell()
        for _ in range(n_tensors):
            nlen = _read_u64(ft)
            nm = ft.read(nlen).decode("utf-8")
            nd = _read_u32(ft)
            dims = tuple(_read_u64(ft) for _ in range(nd))
            _ = _read_u32(ft)
            _ = _read_u64(ft)
            tensor_order.append((nm, dims))
        ft.seek(0)
        kv_prefix_bytes = ft.read(kv_end)

    if patch_file_type is not None:
        kv_prefix_bytes = _patch_kv_prefix_file_type(kv_prefix_bytes, patch_file_type)

    # Plan exact aligned offsets & byte counts for every tensor
    plan: List[Tuple[str, Tuple[int, ...], int, int, int, Any]] = []
    rel_off = 0
    for nm, dims in tensor_order:
        tinfo = tmpl_tensors[nm]
        if nm in tensor_providers:
            qid, src = tensor_providers[nm]
        else:
            qid = tinfo.qtype_id
            src = (template_gguf, tinfo.data_offset, tinfo.n_bytes)
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        assert tinfo.n_elements % bsz == 0, f"{nm}: n_elements={tinfo.n_elements} not div by {bsz}"
        n_bytes = (tinfo.n_elements // bsz) * bbytes
        if isinstance(src, np.ndarray):
            assert src.nbytes == n_bytes, f"{nm}: ndarray bytes {src.nbytes} != expected {n_bytes}"
        elif isinstance(src, (bytes, bytearray, memoryview)):
            assert len(src) == n_bytes, f"{nm}: bytes len {len(src)} != expected {n_bytes}"
        else:
            _, _, snb = src
            assert snb == n_bytes, f"{nm}: file slice bytes {snb} != expected {n_bytes}"
        plan.append((nm, dims, qid, rel_off, n_bytes, src))
        rel_off = ((rel_off + n_bytes + align - 1) // align) * align

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    open_files: Dict[Path, BinaryIO] = {}
    try:
        with open(dst_gguf, "wb") as fout:
            fout.write(kv_prefix_bytes)
            for nm, dims, qid, roff, _, _ in plan:
                nb = nm.encode("utf-8")
                fout.write(struct.pack("<Q", len(nb)))
                fout.write(nb)
                fout.write(struct.pack("<I", len(dims)))
                for d in dims:
                    fout.write(struct.pack("<Q", d))
                fout.write(struct.pack("<IQ", qid, roff))

            pos = fout.tell()
            data_start = ((pos + align - 1) // align) * align
            if data_start > pos:
                fout.write(b"\x00" * (data_start - pos))

            for nm, _, _, roff, n_bytes, src in plan:
                target_pos = data_start + roff
                cur_pos = fout.tell()
                if target_pos > cur_pos:
                    fout.write(b"\x00" * (target_pos - cur_pos))
                if isinstance(src, np.ndarray):
                    fout.write(np.ascontiguousarray(src).tobytes())
                elif isinstance(src, (bytes, bytearray, memoryview)):
                    fout.write(src)
                else:
                    spath, soff, snb = src
                    spath = Path(spath)
                    if spath not in open_files:
                        open_files[spath] = open(spath, "rb")
                    fin = open_files[spath]
                    fin.seek(soff)
                    rem = snb
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        assert chunk, f"Unexpected EOF reading {nm} from {spath}"
                        fout.write(chunk)
                        rem -= len(chunk)
    finally:
        for fh in open_files.values():
            fh.close()

    sz = dst_gguf.stat().st_size
    return {
        "dst": str(dst_gguf),
        "n_tensors": len(plan),
        "bytes": sz,
        "gib": round(sz / (1024**3), 4),
    }
