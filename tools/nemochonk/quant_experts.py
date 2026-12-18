"""NemoChonk routed-expert quantization, verification, and NCQ1 pack I/O.

This module is deliberately self-contained enough to be reused by both the
measurement lane (quant_research.py) and the production conversion lane.  The
checkpoint source tensors are MXFP4; all quantization here starts from their
exact fp32 dequantization.  Nothing in this file assumes that the low-bit
representation is lossless — every conversion path reports weight error, and
the pack reader is intended to feed quant_eval.py for end-to-end quality gates.

Python 3.13, CPU torch + numpy.  Windows multiprocessing requires the CLI
entry point guard at the bottom; worker functions are top-level and pickleable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, r'D:\nemochonk-work\tools')
sys.path.insert(0, r'D:\nemochonk-work\torch_ref')

from extract import load_tensor  # noqa: E402
from mxfp4 import dequant_mxfp4_torch  # noqa: E402

TOOLS_DIR = Path(r'D:\nemochonk-work\tools')
OPT_DIR = Path(r'D:\nemochonk-work\opt')
DEFAULT_MANIFEST = TOOLS_DIR / 'manifest.json'
DEFAULT_CALIBRATION = OPT_DIR / 'moe-calibration.npz'
DEFAULT_OUT_DIR = OPT_DIR / 'qexperts'

W1_ROWS, W1_COLS = 4096, 768
W2_ROWS, W2_COLS = 768, 4096
VALUES_PER_EXPERT = W1_ROWS * W1_COLS + W2_ROWS * W2_COLS
MXFP4_BYTES_PER_EXPERT = 3_342_336
TRUNK_MOE_LAYERS = 28
EXPERTS_PER_LAYER = 512

SCALE_KIND_IDS = {'f16': 1, 'e8m0': 2, 'f32': 3}
SCALE_ID_KINDS = {v: k for k, v in SCALE_KIND_IDS.items()}
CODEBOOK_IDS = {'signed': 1, 'nz': 2, 'custom': 3}
CODEBOOK_ID_NAMES = {v: k for k, v in CODEBOOK_IDS.items()}
METHOD_IDS = {
    'rtn-amax': 1,
    'rtn-ls': 2,
    'gptq': 3,
    'gptq-w1': 4,
    'gptq-w2': 5,
}
METHOD_ID_NAMES = {v: k for k, v in METHOD_IDS.items()}

LAYER_KIND_TRUNK = 0
LAYER_KIND_MTP = 1


@dataclass(frozen=True)
class QuantFormat:
    """Scalar groupwise format descriptor.

    group_size is input-column values per scale group.  Zero means one group per
    row (implemented/stored as the actual column count).  scale_kind is f16,
    e8m0, or f32.  codebook is signed, nz, or custom.
    """
    bits: int
    group_size: int
    scale_kind: str
    codebook: str
    name: str
    custom_levels: tuple[float, ...] | None = None

    def effective_group(self, cols: int) -> int:
        return int(cols if self.group_size == 0 else self.group_size)


FORMAT_PROFILES = {
    # The user-requested plain integer controls.
    'q2z-row-f16': QuantFormat(2, 0, 'f16', 'signed', 'q2z-row-f16'),
    'q2z-g32-f16': QuantFormat(2, 32, 'f16', 'signed', 'q2z-g32-f16'),
    'q2z-g64-f16': QuantFormat(2, 64, 'f16', 'signed', 'q2z-g64-f16'),
    'q2z-g128-f16': QuantFormat(2, 128, 'f16', 'signed', 'q2z-g128-f16'),
    'q3z-row-f16': QuantFormat(3, 0, 'f16', 'signed', 'q3z-row-f16'),
    'q3z-g32-f16': QuantFormat(3, 32, 'f16', 'signed', 'q3z-g32-f16'),
    'q3z-g64-f16': QuantFormat(3, 64, 'f16', 'signed', 'q3z-g64-f16'),
    'q4z-g32-f16': QuantFormat(4, 32, 'f16', 'signed', 'q4z-g32-f16'),
    # Symmetric no-zero half-step books.  At 2 bits these are +-0.5, +-1.5.
    'q2nz-g32-f16': QuantFormat(2, 32, 'f16', 'nz', 'q2nz-g32-f16'),
    'q2nz-g64-f16': QuantFormat(2, 64, 'f16', 'nz', 'q2nz-g64-f16'),
    'q2nz-g128-f16': QuantFormat(2, 128, 'f16', 'nz', 'q2nz-g128-f16'),
    'q2nz-g32-e8': QuantFormat(2, 32, 'e8m0', 'nz', 'q2nz-g32-e8'),
    'q2nz-g64-e8': QuantFormat(2, 64, 'e8m0', 'nz', 'q2nz-g64-e8'),
    'q2nz-g128-e8': QuantFormat(2, 128, 'e8m0', 'nz', 'q2nz-g128-e8'),
    # 3-bit hot-tier candidates for asymmetric layouts.
    'q3nz-g64-f16': QuantFormat(3, 64, 'f16', 'nz', 'q3nz-g64-f16'),
    'q3nz-g128-f16': QuantFormat(3, 128, 'f16', 'nz', 'q3nz-g128-f16'),
}


def parse_format(spec: str) -> QuantFormat:
    """Parse a named profile or `qBITS[z/nz]-gGROUP-SCALE` / `qBITSz-row-SCALE`."""
    if spec in FORMAT_PROFILES:
        return FORMAT_PROFILES[spec]
    raise KeyError(
        f'unknown format profile {spec!r}; available: ' + ', '.join(sorted(FORMAT_PROFILES))
    )


def levels_for_format(fmt: QuantFormat, custom: np.ndarray | None = None) -> np.ndarray:
    nlev = 1 << fmt.bits
    if fmt.codebook == 'custom':
        if custom is not None:
            lev = np.asarray(custom, dtype=np.float32).reshape(-1)
        elif fmt.custom_levels is not None:
            lev = np.asarray(fmt.custom_levels, dtype=np.float32).reshape(-1)
        else:
            raise ValueError('custom codebook selected without levels')
        if lev.size != nlev:
            raise ValueError(f'custom codebook has {lev.size} levels, need {nlev}')
        order = np.argsort(lev)
        if not np.all(np.diff(lev[order]) >= 0):
            raise ValueError('custom levels cannot be sorted')
        return lev[order].copy()
    if fmt.codebook == 'signed':
        lo = -(1 << (fmt.bits - 1))
        hi = (1 << (fmt.bits - 1)) - 1
        return np.arange(lo, hi + 1, dtype=np.float32)
    if fmt.codebook == 'nz':
        positive = np.arange(1, (1 << (fmt.bits - 1)) + 1, dtype=np.float32) - np.float32(0.5)
        return np.concatenate([-positive[::-1], positive]).astype(np.float32)
    raise ValueError(f'unknown codebook {fmt.codebook}')


def scale_itemsize(kind: str) -> int:
    if kind == 'f16':
        return 2
    if kind == 'e8m0':
        return 1
    if kind == 'f32':
        return 4
    raise ValueError(f'unknown scale kind {kind}')


def matrix_layout(rows: int, cols: int, bits: int, group_size: int, scale_kind: str):
    if cols % group_size:
        raise ValueError(f'cols {cols} not divisible by group size {group_size}')
    if (bits * group_size) % 8:
        raise ValueError(f'{bits}-bit groups of {group_size} are not byte aligned')
    ng = cols // group_size
    group_bytes = bits * group_size // 8
    code_row_stride = ng * group_bytes
    scale_row_stride = ng * scale_itemsize(scale_kind)
    return ng, group_bytes, code_row_stride, scale_row_stride


def matrix_storage_bytes(rows: int, cols: int, fmt: QuantFormat) -> int:
    g = fmt.effective_group(cols)
    _, _, cb, sb = matrix_layout(rows, cols, fmt.bits, g, fmt.scale_kind)
    return rows * (cb + sb)


def expert_storage_bytes(fmt: QuantFormat) -> int:
    return (matrix_storage_bytes(W1_ROWS, W1_COLS, fmt)
            + matrix_storage_bytes(W2_ROWS, W2_COLS, fmt))


def expert_effective_bpw(fmt: QuantFormat) -> float:
    return expert_storage_bytes(fmt) * 8.0 / VALUES_PER_EXPERT


def mass_gib(bytes_per_expert: float, layers: int = TRUNK_MOE_LAYERS) -> float:
    return bytes_per_expert * EXPERTS_PER_LAYER * layers / float(1 << 30)


def nearest_level_indices(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Nearest-neighbour indices into a sorted ascending level table."""
    if levels.size == 1:
        return np.zeros_like(values, dtype=np.uint8)
    edges = (levels[:-1] + levels[1:]).astype(np.float32) * np.float32(0.5)
    return np.searchsorted(edges, values, side='left').astype(np.uint8)


def encode_scales(scales: np.ndarray, kind: str) -> np.ndarray:
    """Quantize fp32 scale values to their storage dtype and return stored array."""
    x = np.asarray(scales, dtype=np.float32)
    if kind == 'f16':
        return x.astype('<f2')
    if kind == 'f32':
        return x.astype('<f4')
    if kind == 'e8m0':
        if np.any(x < 0):
            raise ValueError('e8m0 scales are positive only; use f16 for signed scales')
        out = np.zeros(x.shape, dtype=np.uint8)
        nz = np.isfinite(x) & (x > 0)
        if np.any(nz):
            exponents = np.rint(np.log2(x[nz])).astype(np.int32)
            # Byte zero is reserved for exact zero in NCQ1.  Nonzero bytes use
            # scale=2^(byte-127), so representable exponents are -126..127.
            exponents = np.clip(exponents, -126, 127)
            out[nz] = (exponents + 127).astype(np.uint8)
        if np.any(~np.isfinite(x)):
            raise ValueError('non-finite scale')
        return out
    raise ValueError(f'unknown scale kind {kind}')


def decode_scales(stored: np.ndarray, kind: str) -> np.ndarray:
    if kind == 'f16':
        return np.asarray(stored, dtype='<f2').astype(np.float32)
    if kind == 'f32':
        return np.asarray(stored, dtype='<f4').astype(np.float32)
    if kind == 'e8m0':
        b = np.asarray(stored, dtype=np.uint8)
        if np.any(b == 255):
            raise ValueError('e8m0 scale byte 255 is invalid in NCQ1')
        out = np.zeros(b.shape, dtype=np.float32)
        nz = b != 0
        out[nz] = np.exp2(b[nz].astype(np.int32) - 127).astype(np.float32)
        return out
    raise ValueError(f'unknown scale kind {kind}')


def roundtrip_scale(scales: np.ndarray, kind: str) -> np.ndarray:
    return decode_scales(encode_scales(scales, kind), kind)


def _safe_divide_values(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    nz = scales != 0
    out[nz] = values[nz] / scales[nz]
    return out


def fit_group_scales(
    blocks: np.ndarray,
    importance: np.ndarray,
    levels: np.ndarray,
    scale_kind: str,
    mode: str = 'ls',
    iterations: int = 6,
    start_factors: Sequence[float] = (0.75, 1.0, 1.25),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-block scale/code indices for one row-major block matrix.

    blocks is [nblocks, group_size], importance the same shape.  The objective
    is sum_i importance_i * (block_i - scale*level_i)^2.  `amax` is the plain
    RTN baseline; `ls` performs a few Lloyd-style scale refits from multiple
    deterministic starts and chooses the lowest weighted error.
    """
    b = np.asarray(blocks, dtype=np.float32)
    imp = np.asarray(importance, dtype=np.float32)
    if b.ndim != 2 or imp.shape != b.shape:
        raise ValueError(f'bad blocks/importance shapes {b.shape} {imp.shape}')
    levels = np.asarray(levels, dtype=np.float32)
    nb = b.shape[0]
    if nb == 0:
        return (np.empty(0, dtype=np.float32), np.empty((0, b.shape[1]), np.uint8),
                np.empty(0, dtype=np.float64))
    max_level_abs = float(np.max(np.abs(levels)))
    amax = np.max(np.abs(b), axis=1).astype(np.float32)
    base = np.where(amax > 0, amax / max(max_level_abs, 1e-30), 0).astype(np.float32)

    def finish_with_scale(scale_in: np.ndarray):
        eff = roundtrip_scale(scale_in.astype(np.float32), scale_kind)
        vals = _safe_divide_values(b, np.repeat(eff, b.shape[1]).reshape(b.shape))
        idx = nearest_level_indices(vals.reshape(nb, -1), levels)
        q = levels[idx] * eff[:, None]
        diff = (b - q).astype(np.float64)
        sse = np.sum(imp.astype(np.float64) * diff * diff, axis=1)
        zero = amax == 0
        if np.any(zero):
            eff[zero] = 0
            idx[zero] = 0
            sse[zero] = 0
        return eff, idx, sse

    if mode == 'amax':
        return finish_with_scale(base)
    if mode != 'ls':
        raise ValueError(f'unknown scale fitting mode {mode}')

    signed_scale_ok = scale_kind in ('f16', 'f32')
    asymmetric = not np.allclose(levels, -levels[::-1])
    signs = (1.0, -1.0) if signed_scale_ok and asymmetric else (1.0,)
    best_s = np.zeros(nb, dtype=np.float32)
    best_idx = np.zeros((nb, b.shape[1]), dtype=np.uint8)
    best_sse = np.full(nb, np.inf, dtype=np.float64)

    for factor in start_factors:
        for sign in signs:
            scale = base * np.float32(factor * sign)
            scale = np.where(scale != 0, scale, np.float32(1e-30 * sign)).astype(np.float32)
            local_best_s = np.array(scale, dtype=np.float32, copy=True)
            local_best_sse = np.full(nb, np.inf, dtype=np.float64)
            local_best_idx = np.zeros_like(best_idx)
            for _ in range(max(1, iterations)):
                inv = np.zeros_like(scale)
                nz = scale != 0
                inv[nz] = 1.0 / scale[nz]
                idx = nearest_level_indices(b * inv[:, None], levels)
                qv = levels[idx]
                num = np.sum(imp * b * qv, axis=1, dtype=np.float64)
                den = np.sum(imp * qv * qv, axis=1, dtype=np.float64)
                new = np.zeros(nb, dtype=np.float32)
                ok = den > 0
                new[ok] = (num[ok] / den[ok]).astype(np.float32)
                new[~np.isfinite(new)] = 0
                eff, idx2, sse = finish_with_scale(new)
                better = sse < local_best_sse
                local_best_sse[better] = sse[better]
                local_best_s[better] = eff[better]
                local_best_idx[better] = idx2[better]
                movement = np.max(np.abs(new - scale)) if nb else 0.0
                scale = new
                if not np.isfinite(movement) or movement < 1e-12:
                    break
            better = local_best_sse < best_sse
            best_sse[better] = local_best_sse[better]
            best_s[better] = local_best_s[better]
            best_idx[better] = local_best_idx[better]

    # A zero-weight block must dequantize exactly to zero.  Since scale zero
    # annihilates every level, the code values do not matter; use zero.
    zero = amax == 0
    if np.any(zero):
        best_s[zero] = 0
        best_idx[zero] = 0
        best_sse[zero] = 0
    return best_s, best_idx, best_sse


@dataclass
class QuantizedMatrix:
    rows: int
    cols: int
    bits: int
    group_size: int
    scale_kind: str
    codebook: str
    levels: np.ndarray
    codes: np.ndarray       # uint8 [rows, cols], level-table indices
    scales: np.ndarray      # fp32 effective stored scales [rows, cols/group]
    method: str

    def dequant(self) -> np.ndarray:
        ng = self.cols // self.group_size
        if self.scales.shape != (self.rows, ng):
            raise ValueError(f'scale shape {self.scales.shape}, expected {(self.rows, ng)}')
        expanded = np.repeat(self.scales, self.group_size, axis=1)
        return self.levels[self.codes.astype(np.int32)].astype(np.float32) * expanded


def quantize_matrix_rtn(
    w: np.ndarray,
    fmt: QuantFormat,
    importance: np.ndarray | None = None,
    scale_mode: str = 'ls',
    custom_levels: np.ndarray | None = None,
    iterations: int = 6,
) -> QuantizedMatrix:
    W = np.asarray(w, dtype=np.float32)
    rows, cols = W.shape
    if not np.isfinite(W).all():
        raise ValueError('non-finite weight')
    group = fmt.effective_group(cols)
    ng, _, _, _ = matrix_layout(rows, cols, fmt.bits, group, fmt.scale_kind)
    levels = levels_for_format(fmt, custom_levels)
    if importance is None:
        imp1 = np.ones(cols, dtype=np.float32)
    else:
        imp1 = np.asarray(importance, dtype=np.float32).reshape(-1)
        if imp1.size != cols:
            raise ValueError(f'importance length {imp1.size}, cols {cols}')
        imp1 = np.maximum(imp1, 0)
    codes = np.empty((rows, cols), dtype=np.uint8)
    scales = np.empty((rows, ng), dtype=np.float32)
    row_chunk = max(1, min(rows, 65536 // max(1, cols)))
    imp_blocks = imp1.reshape(ng, group)
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        nr = r1 - r0
        b = W[r0:r1].reshape(nr * ng, group)
        im = np.tile(imp_blocks, (nr, 1))
        s, idx, _ = fit_group_scales(
            b, im, levels, fmt.scale_kind, mode=scale_mode, iterations=iterations
        )
        scales[r0:r1] = s.reshape(nr, ng)
        codes[r0:r1] = idx.reshape(nr, cols)
    return QuantizedMatrix(rows, cols, fmt.bits, group, fmt.scale_kind, fmt.codebook,
                           levels, codes, scales, 'rtn-' + scale_mode)


def make_weighted_hessian(
    x: np.ndarray,
    sample_weight: np.ndarray | None = None,
    percdamp: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (upper Cholesky factor of inverse H, damped diagonal).

    H is the input second moment X^T diag(sw) X.  Damping is percdamp times the
    mean diagonal, matching the classic GPTQ convention.  The returned upper
    factor is fp32 for use in the sequential feedback loop.
    """
    X = np.asarray(x, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError('calibration X must be 2-D')
    if sample_weight is None:
        sw = np.ones(X.shape[0], dtype=np.float64)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if sw.size != X.shape[0]:
            raise ValueError('sample weight length mismatch')
        sw = np.maximum(sw, 0)
    if not np.any(sw > 0):
        sw = np.ones(X.shape[0], dtype=np.float64)
    sw = sw / np.mean(sw)
    Xw = X * np.sqrt(sw)[:, None]
    H = Xw.T @ Xw
    diag0 = np.diag(H).copy()
    dead = diag0 <= 0
    if np.any(dead):
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))
    if not np.isfinite(mean_diag) or mean_diag <= 0:
        mean_diag = 1.0
    damp = float(percdamp) * mean_diag
    eye = np.eye(X.shape[1], dtype=np.float64)
    # Low-sample Hessians are singular.  Retry with stronger damping rather
    # than failing the whole conversion after hours of work.
    factor = 1.0
    last_error = None
    for _ in range(5):
        try:
            Hd = H + (damp * factor) * eye
            inv = np.linalg.inv(Hd)
            upper = np.linalg.cholesky(inv).T.astype(np.float32)
            return upper, np.diag(Hd).astype(np.float32)
        except np.linalg.LinAlgError as exc:
            last_error = exc
            factor *= 10.0
    raise np.linalg.LinAlgError(f'GPTQ Hessian inversion failed after damping retries: {last_error}')


def quantize_matrix_gptq(
    w: np.ndarray,
    fmt: QuantFormat,
    calibration_x: np.ndarray,
    sample_weight: np.ndarray | None = None,
    percdamp: float = 0.03,
    scale_mode: str = 'ls',
    custom_levels: np.ndarray | None = None,
    blocksize: int = 128,
    hessian_upper: np.ndarray | None = None,
    hessian_diag: np.ndarray | None = None,
    iterations: int = 5,
) -> QuantizedMatrix:
    """GPTQ/LDLQ-style sequential rounding for W [out_rows, in_cols].

    This follows the validated fp4q_gptq implementation in Basalt's conversion
    lane: after each column is rounded, its inverse-Hessian-scaled error is
    propagated into the not-yet-rounded columns.  Group scales are fitted when
    the group boundary is reached, using the Hessian diagonal as importance.
    """
    W = np.array(w, dtype=np.float32, copy=True)
    rows, cols = W.shape
    X = np.asarray(calibration_x, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != cols:
        raise ValueError(f'calibration shape {X.shape}, weight cols {cols}')
    group = fmt.effective_group(cols)
    if group > 1024:
        raise ValueError('row-wise GPTQ groups are supported, but very large groups are slow')
    ng, _, _, _ = matrix_layout(rows, cols, fmt.bits, group, fmt.scale_kind)
    levels = levels_for_format(fmt, custom_levels)
    if hessian_upper is None or hessian_diag is None:
        hessian_upper, hessian_diag = make_weighted_hessian(
            X, sample_weight=sample_weight, percdamp=percdamp
        )
    Hinv = np.asarray(hessian_upper, dtype=np.float32)
    dg = np.asarray(hessian_diag, dtype=np.float32)
    if Hinv.shape != (cols, cols) or dg.shape != (cols,):
        raise ValueError('prepared Hessian shape mismatch')
    codes = np.empty((rows, cols), dtype=np.uint8)
    scales = np.empty((rows, ng), dtype=np.float32)

    # Keep processing blocks aligned to quantization-group boundaries.  This
    # preserves GPTQ's group-scale semantics for 32/64/128 and row groups.
    if group >= blocksize:
        block = group
    else:
        block = max(group, (blocksize // group) * group)

    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros((rows, count), dtype=np.float32)
        HI = Hinv[i1:i2, i1:i2]
        for i in range(count):
            c = i1 + i
            if c % group == 0:
                ge = min(c + group, cols)
                local_end = ge - i1
                if local_end > count:
                    raise RuntimeError('internal GPTQ block/group alignment error')
                cur = W1[:, i:local_end]
                imp_cols = dg[c:ge].astype(np.float32)
                imp = np.tile(imp_cols[None, :], (rows, 1))
                s, _, _ = fit_group_scales(
                    cur, imp, levels, fmt.scale_kind, mode=scale_mode,
                    iterations=iterations,
                )
                scales[:, c // group] = s
            sd = scales[:, c // group]
            vals = _safe_divide_values(W1[:, i], sd)
            qidx = nearest_level_indices(vals, levels)
            q = levels[qidx] * sd
            codes[:, c] = qidx
            diag = float(HI[i, i])
            if not np.isfinite(diag) or abs(diag) < 1e-12:
                err = np.zeros(rows, dtype=np.float32)
            else:
                err = (W1[:, i] - q) / np.float32(diag)
            # Including column i turns W1[:,i] into exactly the quantized
            # value before subsequent feedback, as in fp4q_gptq.
            W1[:, i:] -= np.outer(err, HI[i, i:]).astype(np.float32)
            E1[:, i] = err
        if i2 < cols:
            W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return QuantizedMatrix(rows, cols, fmt.bits, group, fmt.scale_kind, fmt.codebook,
                           levels, codes, scales, 'gptq')


def quantize_matrix(
    w: np.ndarray,
    fmt: QuantFormat,
    method: str,
    calibration_x: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    importance: np.ndarray | None = None,
    percdamp: float = 0.03,
    scale_mode: str = 'ls',
    custom_levels: np.ndarray | None = None,
) -> QuantizedMatrix:
    if method == 'rtn-amax':
        return quantize_matrix_rtn(w, fmt, importance, 'amax', custom_levels)
    if method == 'rtn-ls':
        return quantize_matrix_rtn(w, fmt, importance, 'ls', custom_levels)
    if method in ('gptq', 'gptq-w1', 'gptq-w2'):
        if calibration_x is None:
            raise ValueError(f'{method} requires calibration inputs')
        return quantize_matrix_gptq(
            w, fmt, calibration_x, sample_weight, percdamp, scale_mode, custom_levels
        )
    raise ValueError(f'unknown quantization method {method}')


# ---- bit packing / scale-plane serialization -------------------------------------------------


def pack_codes(codes: np.ndarray, bits: int, group_size: int) -> np.ndarray:
    """Pack level indices [rows, cols] row-major, groupwise little-endian bit order.

    Value order within a group is input-column order.  For 2 bits every byte is
    v0 | v1<<2 | v2<<4 | v3<<6; for 4 bits v0 | v1<<4; for 3 bits the canonical
    8-values-in-3-bytes little-endian bitstream documented in SPEC-EXPERT-NCQ1.
    """
    c = np.asarray(codes, dtype=np.uint8)
    rows, cols = c.shape
    if cols % group_size:
        raise ValueError('columns not divisible by group size')
    if (bits * group_size) % 8:
        raise ValueError('bit-packed group is not byte aligned')
    ng = cols // group_size
    gb = bits * group_size // 8
    g = c.reshape(rows, ng, group_size)
    if bits == 2:
        if group_size % 4:
            raise ValueError('2-bit groups must be multiples of 4')
        v = g.reshape(rows, ng, group_size // 4, 4).astype(np.uint16)
        p = (v[..., 0] | (v[..., 1] << 2) | (v[..., 2] << 4) | (v[..., 3] << 6)).astype(np.uint8)
    elif bits == 4:
        if group_size % 2:
            raise ValueError('4-bit groups must be even')
        v = g.reshape(rows, ng, group_size // 2, 2).astype(np.uint16)
        p = (v[..., 0] | (v[..., 1] << 4)).astype(np.uint8)
    elif bits == 3:
        if group_size % 8:
            raise ValueError('3-bit groups must be multiples of 8')
        v = g.reshape(rows, ng, group_size // 8, 8).astype(np.uint16)
        b0 = (v[..., 0] | (v[..., 1] << 3) | ((v[..., 2] & 3) << 6)).astype(np.uint8)
        b1 = ((v[..., 2] >> 2) | (v[..., 3] << 1) | (v[..., 4] << 4)
              | ((v[..., 5] & 1) << 7)).astype(np.uint8)
        b2 = ((v[..., 5] >> 1) | (v[..., 6] << 2) | (v[..., 7] << 5)).astype(np.uint8)
        p = np.stack([b0, b1, b2], axis=-1).reshape(rows, ng, gb)
    else:
        raise ValueError(f'packing for {bits} bits not implemented')
    return np.ascontiguousarray(p.reshape(rows, ng * gb))


def unpack_codes(packed: np.ndarray, rows: int, cols: int, bits: int, group_size: int) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8)
    if cols % group_size or (bits * group_size) % 8:
        raise ValueError('invalid packed shape parameters')
    ng = cols // group_size
    gb = bits * group_size // 8
    p = p.reshape(rows, ng, gb)
    if bits == 2:
        per_byte = 4
        v = np.empty((rows, ng, gb, per_byte), dtype=np.uint8)
        shifts = np.arange(per_byte, dtype=np.uint8) * np.uint8(2)
        vals = ((p[..., None] >> shifts) & np.uint8(3)).astype(np.uint8)
        v[:] = vals
        out = v.reshape(rows, ng, group_size)
    elif bits == 4:
        v = np.empty((rows, ng, gb, 2), dtype=np.uint8)
        v[..., 0] = p & np.uint8(0x0F)
        v[..., 1] = (p >> 4) & np.uint8(0x0F)
        out = v.reshape(rows, ng, group_size)
    elif bits == 3:
        if gb % 3:
            raise ValueError('3-bit group byte count must be a multiple of 3')
        b = p.reshape(rows, ng, gb // 3, 3)
        v = np.empty((rows, ng, gb // 3, 8), dtype=np.uint8)
        b0 = b[..., 0].astype(np.uint16)
        b1 = b[..., 1].astype(np.uint16)
        b2 = b[..., 2].astype(np.uint16)
        v[..., 0] = (b0 & 7).astype(np.uint8)
        v[..., 1] = ((b0 >> 3) & 7).astype(np.uint8)
        v[..., 2] = (((b0 >> 6) & 3) | ((b1 & 1) << 2)).astype(np.uint8)
        v[..., 3] = ((b1 >> 1) & 7).astype(np.uint8)
        v[..., 4] = ((b1 >> 4) & 7).astype(np.uint8)
        v[..., 5] = (((b1 >> 7) & 1) | ((b2 & 3) << 1)).astype(np.uint8)
        v[..., 6] = ((b2 >> 2) & 7).astype(np.uint8)
        v[..., 7] = ((b2 >> 5) & 7).astype(np.uint8)
        out = v.reshape(rows, ng, group_size)
    else:
        raise ValueError(f'unpacking for {bits} bits not implemented')
    return np.ascontiguousarray(out.reshape(rows, cols))


def scales_to_bytes(scales: np.ndarray, kind: str) -> np.ndarray:
    stored = encode_scales(scales, kind)
    contiguous = np.ascontiguousarray(stored)
    return contiguous.view(np.uint8).reshape(contiguous.shape[0], -1)


def scales_from_bytes(buf: np.ndarray, rows: int, ng: int, kind: str) -> np.ndarray:
    item = scale_itemsize(kind)
    arr = np.asarray(buf, dtype=np.uint8).reshape(rows, ng * item)
    if kind == 'f16':
        return arr.view('<f2').reshape(rows, ng).astype(np.float32)
    if kind == 'f32':
        return arr.view('<f4').reshape(rows, ng).astype(np.float32)
    if kind == 'e8m0':
        return decode_scales(arr.reshape(rows, ng), kind)
    raise ValueError(kind)


# ---- NCQ1 binary pack format -----------------------------------------------------------------

LAYER_MAGIC = b'NCQLAY01'
EXPERT_MAGIC = b'NCQEXP01'
NCQ_VERSION = 1
LAYER_HEADER_BYTES = 128
EXPERT_HEADER_BYTES = 256
INDEX_ENTRY_BYTES = 32


def _align(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def _put(fmt: str, buf: bytearray, offset: int, *values):
    struct.pack_into(fmt, buf, offset, *values)


def serialize_expert_record(expert_id: int, qm1: QuantizedMatrix, qm2: QuantizedMatrix,
                            method: str) -> bytes:
    if (qm1.rows, qm1.cols) != (W1_ROWS, W1_COLS) or (qm2.rows, qm2.cols) != (W2_ROWS, W2_COLS):
        raise ValueError('NCQ1 currently requires NemoChonk W1 [4096,768] and W2 [768,4096]')
    for a, b, label in ((qm1, qm2, 'pair'),):
        pass
    if (qm1.bits, qm1.group_size, qm1.scale_kind, qm1.codebook) != (
            qm2.bits, qm2.group_size, qm2.scale_kind, qm2.codebook):
        # The index format permits per-expert mixed profiles only when both
        # matrices share one kernel profile.  Per-matrix mixing is deliberately
        # rejected until an engine contract exists for it.
        raise ValueError('W1/W2 profile mismatch in one expert record')
    if not np.array_equal(qm1.levels, qm2.levels):
        raise ValueError('W1/W2 level table mismatch')

    c1 = pack_codes(qm1.codes, qm1.bits, qm1.group_size)
    s1 = scales_to_bytes(qm1.scales, qm1.scale_kind)
    c2 = pack_codes(qm2.codes, qm2.bits, qm2.group_size)
    s2 = scales_to_bytes(qm2.scales, qm2.scale_kind)

    off1c = _align(EXPERT_HEADER_BYTES)
    off1s = _align(off1c + c1.nbytes)
    off2c = _align(off1s + s1.nbytes)
    off2s = _align(off2c + c2.nbytes)
    end = _align(off2s + s2.nbytes)
    out = bytearray(end)
    _put('<8s', out, 0, EXPERT_MAGIC)
    _put('<I', out, 8, NCQ_VERSION)
    _put('<I', out, 12, EXPERT_HEADER_BYTES)
    _put('<I', out, 16, int(expert_id))
    _put('<I', out, 20, 2)
    _put('<B', out, 24, qm1.bits)
    _put('<B', out, 25, SCALE_KIND_IDS[qm1.scale_kind])
    _put('<B', out, 26, CODEBOOK_IDS[qm1.codebook])
    _put('<B', out, 27, 0)
    _put('<H', out, 28, qm1.group_size)
    _put('<H', out, 30, METHOD_IDS[method])
    _put('<I', out, 32, qm1.rows)
    _put('<I', out, 36, qm1.cols)
    _put('<I', out, 40, qm2.rows)
    _put('<I', out, 44, qm2.cols)
    _put('<Q', out, 48, off1c)
    _put('<Q', out, 56, off1s)
    _put('<Q', out, 64, off2c)
    _put('<Q', out, 72, off2s)
    _put('<I', out, 80, c1.nbytes)
    _put('<I', out, 84, s1.nbytes)
    _put('<I', out, 88, c2.nbytes)
    _put('<I', out, 92, s2.nbytes)
    _put('<I', out, 96, c1.shape[1])
    _put('<I', out, 100, s1.shape[1])
    _put('<I', out, 104, c2.shape[1])
    _put('<I', out, 108, s2.shape[1])
    data_crc = zlib.crc32(c1.tobytes())
    data_crc = zlib.crc32(s1.tobytes(), data_crc)
    data_crc = zlib.crc32(c2.tobytes(), data_crc)
    data_crc = zlib.crc32(s2.tobytes(), data_crc)
    _put('<I', out, 112, data_crc & 0xFFFFFFFF)
    levels = np.zeros(16, dtype='<f4')
    nlev = min(16, len(qm1.levels))
    levels[:nlev] = qm1.levels[:nlev].astype('<f4')
    struct.pack_into('<16f', out, 128, *[float(x) for x in levels])
    out[off1c:off1c + c1.nbytes] = c1.tobytes()
    out[off1s:off1s + s1.nbytes] = s1.tobytes()
    out[off2c:off2c + c2.nbytes] = c2.tobytes()
    out[off2s:off2s + s2.nbytes] = s2.tobytes()
    return bytes(out)


class LayerPackWriter:
    """Streaming NCQ1 layer writer.  Does not retain quantized experts."""

    def __init__(self, path: os.PathLike | str, n_experts: int, checkpoint_sublayer: int,
                 layer_kind: int, profile: str, method: str, fmt: QuantFormat):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.n_experts = int(n_experts)
        self.checkpoint_sublayer = int(checkpoint_sublayer)
        self.layer_kind = int(layer_kind)
        self.profile = profile
        self.method = method
        self.fmt = fmt
        self.index_offset = LAYER_HEADER_BYTES
        self.payload_offset = _align(LAYER_HEADER_BYTES + INDEX_ENTRY_BYTES * self.n_experts)
        self.payload_len = 0
        self.entries = []
        self.payload_crc = 0
        self.f = open(self.path, 'w+b')
        self.f.truncate(self.payload_offset)
        self.f.seek(self.payload_offset)

    def _write_payload(self, data: bytes):
        self.payload_crc = zlib.crc32(data, self.payload_crc)
        self.f.write(data)
        self.payload_len += len(data)

    def add_expert(self, expert_id: int, qm1: QuantizedMatrix, qm2: QuantizedMatrix):
        pad = (-self.payload_len) % 64
        if pad:
            self._write_payload(b'\x00' * pad)
        rec = serialize_expert_record(expert_id, qm1, qm2, self.method)
        rel = self.payload_len
        crc = zlib.crc32(rec) & 0xFFFFFFFF
        self._write_payload(rec)
        self.entries.append((int(expert_id), rel, len(rec), crc))

    def finish(self):
        if len(self.entries) != self.n_experts:
            raise RuntimeError(f'wrote {len(self.entries)} experts, expected {self.n_experts}')
        payload_bytes = self.payload_len
        end = self.payload_offset + payload_bytes
        self.f.seek(self.index_offset)
        for expert_id, rel, nbytes, crc in self.entries:
            entry = struct.pack('<QIIIIQ', rel, nbytes, expert_id, crc, 0, 0)
            self.f.write(entry)
        header = bytearray(LAYER_HEADER_BYTES)
        _put('<8s', header, 0, LAYER_MAGIC)
        _put('<I', header, 8, NCQ_VERSION)
        _put('<I', header, 12, LAYER_HEADER_BYTES)
        _put('<i', header, 16, self.checkpoint_sublayer)
        _put('<I', header, 20, self.layer_kind)
        _put('<I', header, 24, self.n_experts)
        _put('<I', header, 28, INDEX_ENTRY_BYTES)
        _put('<Q', header, 32, self.index_offset)
        _put('<Q', header, 40, self.payload_offset)
        _put('<Q', header, 48, payload_bytes)
        _put('<B', header, 56, self.fmt.bits)
        _put('<B', header, 57, SCALE_KIND_IDS[self.fmt.scale_kind])
        _put('<B', header, 58, CODEBOOK_IDS[self.fmt.codebook])
        _put('<B', header, 59, METHOD_IDS[self.method])
        _put('<H', header, 60, self.fmt.group_size)
        _put('<H', header, 62, 0)
        header[64:80] = self.profile.encode('ascii')[:15].ljust(16, b'\x00')
        header[80:96] = self.method.encode('ascii')[:15].ljust(16, b'\x00')
        _put('<I', header, 96, self.payload_crc & 0xFFFFFFFF)
        self.f.seek(0)
        self.f.write(header)
        self.f.truncate(end)
        self.f.close()


class ExpertPackReader:
    """Random-access reader for one NCQ1 layer pack."""

    def __init__(self, path: os.PathLike | str):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=np.uint8, mode='r')
        if bytes(self.data[0:8]) != LAYER_MAGIC:
            raise ValueError(f'{self.path}: bad layer magic')
        self.version = int(struct.unpack_from('<I', self.data, 8)[0])
        if self.version != NCQ_VERSION:
            raise ValueError(f'{self.path}: unsupported NCQ version {self.version}')
        self.checkpoint_sublayer = int(struct.unpack_from('<i', self.data, 16)[0])
        self.layer_kind = int(struct.unpack_from('<I', self.data, 20)[0])
        self.n_experts = int(struct.unpack_from('<I', self.data, 24)[0])
        self.index_offset = int(struct.unpack_from('<Q', self.data, 32)[0])
        self.payload_offset = int(struct.unpack_from('<Q', self.data, 40)[0])
        self.payload_bytes = int(struct.unpack_from('<Q', self.data, 48)[0])
        self.profile = bytes(self.data[64:80]).split(b'\x00', 1)[0].decode('ascii', 'replace')
        self.method = bytes(self.data[80:96]).split(b'\x00', 1)[0].decode('ascii', 'replace')
        self.entries = {}
        for i in range(self.n_experts):
            off = self.index_offset + i * INDEX_ENTRY_BYTES
            rel, nbytes, expert_id, crc, flags, _ = struct.unpack_from('<QIIIIQ', self.data, off)
            self.entries[int(expert_id)] = (int(rel), int(nbytes), int(crc), int(flags))

    def has_expert(self, expert_id: int) -> bool:
        return int(expert_id) in self.entries

    def expert(self, expert_id: int) -> tuple[QuantizedMatrix, QuantizedMatrix]:
        expert_id = int(expert_id)
        if expert_id not in self.entries:
            raise KeyError(f'expert {expert_id} not present in {self.path}')
        rel, nbytes, expected_crc, _ = self.entries[expert_id]
        base = self.payload_offset + rel
        rec = self.data[base:base + nbytes]
        if (zlib.crc32(bytes(rec)) & 0xFFFFFFFF) != expected_crc:
            raise ValueError(f'{self.path} expert {expert_id}: crc mismatch')
        return parse_expert_record(rec)

    def close(self):
        self.data = None


def _read_matrix_section(rec, offset: int, nbytes: int):
    return rec[offset:offset + nbytes]


def parse_expert_record(rec) -> tuple[QuantizedMatrix, QuantizedMatrix]:
    """Parse one expert record memory slice into dequantizable matrices."""
    if bytes(rec[0:8]) != EXPERT_MAGIC:
        raise ValueError('bad expert magic')
    version = int(struct.unpack_from('<I', rec, 8)[0])
    if version != NCQ_VERSION:
        raise ValueError(f'unsupported expert version {version}')
    bits = int(struct.unpack_from('<B', rec, 24)[0])
    scale_kind = SCALE_ID_KINDS[int(struct.unpack_from('<B', rec, 25)[0])]
    codebook = CODEBOOK_ID_NAMES[int(struct.unpack_from('<B', rec, 26)[0])]
    group = int(struct.unpack_from('<H', rec, 28)[0])
    method = METHOD_ID_NAMES[int(struct.unpack_from('<H', rec, 30)[0])]
    r1, c1, r2, c2 = struct.unpack_from('<IIII', rec, 32)
    o1c, o1s, o2c, o2s = struct.unpack_from('<QQQQ', rec, 48)
    n1c, n1s, n2c, n2s = struct.unpack_from('<IIII', rec, 80)
    st1c, st1s, st2c, st2s = struct.unpack_from('<IIII', rec, 96)
    levels_all = np.frombuffer(bytes(rec[128:192]), dtype='<f4')
    levels = levels_all[:1 << bits].astype(np.float32).copy()

    def one(rows, cols, oc, os_, nc, ns, stc, sts):
        ng = cols // group
        codes_packed = np.asarray(_read_matrix_section(rec, oc, nc), dtype=np.uint8)
        scales_packed = np.asarray(_read_matrix_section(rec, os_, ns), dtype=np.uint8)
        codes_packed = codes_packed.reshape(rows, stc)
        scales_packed = scales_packed.reshape(rows, sts)
        codes = unpack_codes(codes_packed, rows, cols, bits, group)
        scales = scales_from_bytes(scales_packed, rows, ng, scale_kind)
        return QuantizedMatrix(rows, cols, bits, group, scale_kind, codebook,
                               levels, codes, scales, method)

    return (one(r1, c1, o1c, o1s, n1c, n1s, st1c, st1s),
            one(r2, c2, o2c, o2s, n2c, n2s, st2c, st2s))


# ---- checkpoint loading, calibration, quantization, verification ----------------------------


def load_manifest(path: os.PathLike | str = DEFAULT_MANIFEST) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_checkpoint_expert(man: dict, sublayer: int, expert_id: int,
                           layer_kind: int = LAYER_KIND_TRUNK, mtp_index: int = 0):
    if layer_kind == LAYER_KIND_MTP:
        p = f'mtp_layers.{mtp_index}.experts.{expert_id}.'
    else:
        p = f'layers.{sublayer}.experts.{expert_id}.'
    w1p = load_tensor(p + 'w1.weight', man)
    s1 = load_tensor(p + 'w1.weight_scale', man)
    w2p = load_tensor(p + 'w2.weight', man)
    s2 = load_tensor(p + 'w2.weight_scale', man)
    w1 = dequant_mxfp4_torch(w1p, s1, W1_COLS).numpy().astype(np.float32, copy=True)
    w2 = dequant_mxfp4_torch(w2p, s2, W2_COLS).numpy().astype(np.float32, copy=True)
    return w1, w2


def relu2_np(x: np.ndarray) -> np.ndarray:
    c = np.float32(16.0) * np.tanh(x.astype(np.float32) / np.float32(16.0))
    return np.maximum(c, 0).astype(np.float32) ** 2


def selection_sample_weights(selected: np.ndarray, route_weights: np.ndarray, expert_id: int,
                             background_weight: float = 0.25) -> np.ndarray:
    """Activation sample weights for one expert.

    Every fixture row keeps a nonzero background weight so low-sample GPTQ does
    not collapse to a rank-one covariance for rarely selected experts.  Rows in
    which this expert was routed receive their actual renormalized routing
    weight in addition.  The result is mean-normalized; GPTQ scale is invariant
    to an overall Hessian multiplier.
    """
    n = selected.shape[0]
    sw = np.full(n, float(background_weight), dtype=np.float64)
    for t in range(n):
        hits = np.nonzero(selected[t] == expert_id)[0]
        if hits.size:
            sw[t] += float(np.sum(route_weights[t, hits]))
    if not np.any(sw > 0):
        sw[:] = 1.0
    sw /= np.mean(sw)
    return sw.astype(np.float32)


def second_moment_diag(x: np.ndarray, sample_weight: np.ndarray | None = None) -> np.ndarray:
    X = np.asarray(x, dtype=np.float32)
    if sample_weight is None:
        sw = np.ones(X.shape[0], dtype=np.float32)
    else:
        sw = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
    sw = sw / max(float(np.mean(sw)), 1e-30)
    return np.sum((X * X) * sw[:, None], axis=0, dtype=np.float64).astype(np.float32) / float(X.shape[0])


def quantize_expert_pair(
    w1: np.ndarray,
    w2: np.ndarray,
    latent_x: np.ndarray,
    sample_weight: np.ndarray | None,
    fmt: QuantFormat,
    method: str,
    percdamp: float = 0.03,
    scale_mode: str = 'ls',
    custom_levels: np.ndarray | None = None,
    sequential_hidden: bool = False,
) -> tuple[QuantizedMatrix, QuantizedMatrix, dict]:
    """Quantize one W1/W2 expert pair using real latent activations.

    W2 calibration is the exact clamped-ReLU² hidden activation produced by the
    oracle W1.  With sequential_hidden=True the W2 calibration instead uses the
    already-quantized W1, an experiment in exposure correction rather than the
    conventional PTQ input distribution.
    """
    X1 = np.asarray(latent_x, dtype=np.float32)
    sw = sample_weight
    imp1 = second_moment_diag(X1, sw)

    def q1(matrix_method):
        if matrix_method == 'gptq':
            return quantize_matrix_gptq(
                w1, fmt, X1, sw, percdamp, scale_mode, custom_levels
            )
        return quantize_matrix_rtn(
            w1, fmt, imp1, 'amax' if matrix_method == 'rtn-amax' else 'ls', custom_levels
        )

    if method == 'gptq':
        qm1 = q1('gptq')
    elif method == 'gptq-w2':
        qm1 = q1('rtn-ls')
    elif method in ('gptq-w1',):
        qm1 = q1('gptq')
    else:
        qm1 = q1(method)

    if sequential_hidden and method in ('gptq', 'gptq-w1'):
        hinput = relu2_np(X1 @ qm1.dequant().T)
    else:
        hinput = relu2_np(X1 @ w1.T)
    imp2 = second_moment_diag(hinput, sw)

    def q2(matrix_method):
        if matrix_method == 'gptq':
            return quantize_matrix_gptq(
                w2, fmt, hinput, sw, percdamp, scale_mode, custom_levels
            )
        return quantize_matrix_rtn(
            w2, fmt, imp2, 'amax' if matrix_method == 'rtn-amax' else 'ls', custom_levels
        )

    if method == 'gptq':
        qm2 = q2('gptq')
    elif method == 'gptq-w1':
        qm2 = q2('rtn-ls')
    elif method == 'gptq-w2':
        qm2 = q2('gptq')
    else:
        qm2 = q2(method)

    info = {
        'w1_input_rows': int(X1.shape[0]),
        'w2_input_rows': int(hinput.shape[0]),
        'hidden_zero_fraction': float(np.mean(hinput == 0)),
        'hidden_rms': float(np.sqrt(np.mean(hinput.astype(np.float64) ** 2))),
    }
    return qm1, qm2, info


def error_stats_matrix(w: np.ndarray, q: np.ndarray) -> dict:
    diff = q.astype(np.float64) - w.astype(np.float64)
    den = float(np.sqrt(np.sum(w.astype(np.float64) ** 2)))
    num = float(np.sqrt(np.sum(diff * diff)))
    return {
        'rel_fro': num / den if den else 0.0,
        'mse': float(np.mean(diff * diff)),
        'max_abs': float(np.max(np.abs(diff))) if diff.size else 0.0,
    }


def eval_pair_on_latents(w1: np.ndarray, w2: np.ndarray, qm1: QuantizedMatrix,
                         qm2: QuantizedMatrix, latent_x: np.ndarray) -> dict:
    """Layer-local fp32 output error on real latent rows."""
    import torch
    X = torch.from_numpy(np.ascontiguousarray(latent_x, dtype=np.float32))
    W1 = torch.from_numpy(np.ascontiguousarray(w1, dtype=np.float32))
    W2 = torch.from_numpy(np.ascontiguousarray(w2, dtype=np.float32))
    Q1 = torch.from_numpy(np.ascontiguousarray(qm1.dequant(), dtype=np.float32))
    Q2 = torch.from_numpy(np.ascontiguousarray(qm2.dequant(), dtype=np.float32))

    def relu2_torch(x):
        c = 16.0 * torch.tanh(x.float() / 16.0)
        return torch.relu(c).square()

    with torch.no_grad():
        h0 = relu2_torch(X @ W1.T)
        y0 = h0 @ W2.T
        h1 = relu2_torch(X @ Q1.T)
        y1 = h1 @ Q2.T

        def relerr(a, b):
            return float(torch.linalg.vector_norm(b - a) / torch.linalg.vector_norm(a))

        def cosine_flat(a, b):
            aa = a.reshape(-1)
            bb = b.reshape(-1)
            return float((aa @ bb) / torch.clamp(torch.linalg.vector_norm(aa) * torch.linalg.vector_norm(bb), min=1e-30))

        row_num = torch.linalg.vector_norm(y1 - y0, dim=1)
        row_den = torch.clamp(torch.linalg.vector_norm(y0, dim=1), min=1e-30)
        row_rel = row_num / row_den
        return {
            'hidden_rel_l2': relerr(h0, h1),
            'output_rel_l2': relerr(y0, y1),
            'output_cosine': cosine_flat(y0, y1),
            'output_row_rel_l2_mean': float(row_rel.mean()),
            'output_row_rel_l2_p50': float(torch.quantile(row_rel, 0.5)),
            'output_row_rel_l2_p90': float(torch.quantile(row_rel, 0.9)),
            'output_row_rel_l2_max': float(row_rel.max()),
        }


def capture_calibration(out_path: os.PathLike | str, tokens_per_sequence: int = 0) -> Path:
    """Capture MoE latent/routing internals for every trunk MoE block.

    The default corpus is the two frozen fixture token sequences.  The capture
    is a real full-oracle forward, not a synthetic activation model.  Additional
    corpus capture should extend this function rather than replacing the data
    with Gaussian samples.
    """
    import fullmodel
    from graph import parse_blocks
    from dump_fixtures import T006_TOKEN_IDS, T016_TOKEN_IDS

    sequences = [np.asarray(T006_TOKEN_IDS, dtype=np.int32),
                 np.asarray(T016_TOKEN_IDS, dtype=np.int32)]
    if tokens_per_sequence > 0:
        sequences = [s[:tokens_per_sequence] for s in sequences]
    blocks = parse_blocks()
    moe_blocks = [b for b in blocks if b['ffn_kind'] == 'moe']
    by_block = {int(b['blk']): {'latent': [], 'selected': [], 'weights': []} for b in moe_blocks}
    block_sublayer = {int(b['blk']): int(b['mixer_sub']) for b in moe_blocks}

    for ids in sequences:
        def trace(event, block, **tensors):
            if event != 'moe_internals':
                return
            blk = int(block['blk'])
            if blk not in by_block:
                return
            by_block[blk]['latent'].append(tensors['latent'].detach().cpu().numpy().copy())
            by_block[blk]['selected'].append(tensors['selected_expert_indices'].detach().cpu().numpy().copy())
            by_block[blk]['weights'].append(tensors['selected_expert_weights'].detach().cpu().numpy().copy())

        fullmodel.forward(ids.tolist(), trace=trace, debug_blocks=[int(b['blk']) for b in moe_blocks])

    arrays = {
        'format_version': np.asarray([1], dtype=np.int32),
        'blocks': np.asarray(sorted(by_block), dtype=np.int32),
        'sublayers': np.asarray([block_sublayer[b] for b in sorted(by_block)], dtype=np.int32),
        'sequence_count': np.asarray([len(sequences)], dtype=np.int32),
    }
    for si, ids in enumerate(sequences):
        arrays[f'token_ids_{si}'] = ids
    for blk in sorted(by_block):
        arrays[f'latent_b{blk:02d}'] = np.concatenate(by_block[blk]['latent'], axis=0).astype(np.float32)
        arrays[f'selected_b{blk:02d}'] = np.concatenate(by_block[blk]['selected'], axis=0).astype(np.int32)
        arrays[f'weights_b{blk:02d}'] = np.concatenate(by_block[blk]['weights'], axis=0).astype(np.float32)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out


def load_calibration_block(path: os.PathLike | str, block: int):
    z = np.load(path, allow_pickle=False)
    return (z[f'latent_b{block:02d}'].astype(np.float32),
            z[f'selected_b{block:02d}'].astype(np.int32),
            z[f'weights_b{block:02d}'].astype(np.float32))


def quantize_layer_worker(task: dict) -> dict:
    """Multiprocessing worker: quantize one calibration-mapped trunk MoE layer."""
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    t0 = time.time()
    block = int(task['block'])
    sublayer = int(task['sublayer'])
    fmt = parse_format(task['format'])
    method = task['method']
    man = load_manifest(task['manifest'])
    latent, selected, weights = load_calibration_block(task['calibration'], block)
    expert_limit = int(task.get('expert_limit') or EXPERTS_PER_LAYER)
    expert_ids = list(range(min(EXPERTS_PER_LAYER, expert_limit)))
    if task.get('experts'):
        expert_ids = [int(x) for x in task['experts']]
    outdir = Path(task['outdir'])
    outdir.mkdir(parents=True, exist_ok=True)
    pack_path = outdir / f'layer-s{task["sublayer"]:02d}-b{block:02d}-{task["format"]}-{method}.ncq'
    verify_path = pack_path.with_suffix('.verify.json')

    writer = LayerPackWriter(
        pack_path, len(expert_ids), sublayer, LAYER_KIND_TRUNK,
        task['format'], method, fmt,
    )
    rows = []
    max_eval_rows = int(task.get('verify_rows') or 8)
    eval_x = latent[:max_eval_rows]
    for ordinal, expert_id in enumerate(expert_ids):
        et0 = time.time()
        w1, w2 = load_checkpoint_expert(man, sublayer, expert_id)
        sw = selection_sample_weights(
            selected, weights, expert_id, float(task.get('background_weight') or 0.25)
        )
        qm1, qm2, qinfo = quantize_expert_pair(
            w1, w2, latent, sw, fmt, method,
            percdamp=float(task.get('percdamp') or 0.03),
            scale_mode=task.get('scale_mode') or 'ls',
        )
        writer.add_expert(expert_id, qm1, qm2)
        dq1, dq2 = qm1.dequant(), qm2.dequant()
        s1 = error_stats_matrix(w1, dq1)
        s2 = error_stats_matrix(w2, dq2)
        outstats = eval_pair_on_latents(w1, w2, qm1, qm2, eval_x) if max_eval_rows else {}
        rows.append({
            'expert': expert_id,
            'w1_rel_fro': s1['rel_fro'],
            'w2_rel_fro': s2['rel_fro'],
            'w1_max_abs': s1['max_abs'],
            'w2_max_abs': s2['max_abs'],
            'output_rel_l2': outstats.get('output_rel_l2'),
            'hidden_rel_l2': outstats.get('hidden_rel_l2'),
            'seconds': time.time() - et0,
            **qinfo,
        })
        if (ordinal + 1) % int(task.get('progress_every') or 32) == 0:
            print(f'block {block} layer {sublayer}: {ordinal + 1}/{len(expert_ids)} experts', flush=True)
    writer.finish()
    elapsed = time.time() - t0
    summary = {
        'pack': str(pack_path),
        'block': block,
        'sublayer': sublayer,
        'format': task['format'],
        'method': method,
        'percdamp': float(task.get('percdamp') or 0.03),
        'experts': len(expert_ids),
        'elapsed_seconds': elapsed,
        'seconds_per_expert_mean': float(np.mean([r['seconds'] for r in rows])) if rows else 0.0,
        'bytes_per_expert_record_mean': (pack_path.stat().st_size - writer.payload_offset) / max(1, len(expert_ids)),
        'results': rows,
    }
    with open(verify_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    return {
        'pack': str(pack_path),
        'verify': str(verify_path),
        'block': block,
        'sublayer': sublayer,
        'experts': len(expert_ids),
        'elapsed_seconds': elapsed,
    }


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def cmd_capture(args):
    out = capture_calibration(args.out, args.tokens_per_sequence)
    print(f'wrote calibration {out}')
    return 0


def cmd_quantize(args):
    fmt = parse_format(args.format)
    cal = np.load(args.calibration, allow_pickle=False)
    blocks = [int(x) for x in cal['blocks']]
    sublayers = [int(x) for x in cal['sublayers']]
    mapping = dict(zip(blocks, sublayers))
    if args.blocks.strip().lower() == 'all':
        wanted = blocks
    else:
        wanted = parse_int_list(args.blocks)
    tasks = []
    for block in wanted:
        if block not in mapping:
            raise SystemExit(f'block {block} is absent from calibration file {args.calibration}')
        tasks.append({
            'block': block,
            'sublayer': mapping[block],
            'format': args.format,
            'method': args.method,
            'percdamp': args.percdamp,
            'scale_mode': args.scale_mode,
            'background_weight': args.background_weight,
            'calibration': str(args.calibration),
            'manifest': str(args.manifest),
            'outdir': str(args.outdir),
            'expert_limit': args.expert_limit,
            'experts': parse_int_list(args.experts) if args.experts else None,
            'verify_rows': args.verify_rows,
            'progress_every': args.progress_every,
        })
    print(f'quantizing {len(tasks)} layers with {args.workers} workers: format {fmt.name}, method {args.method}', flush=True)
    if args.workers <= 1 or len(tasks) == 1:
        results = [quantize_layer_worker(t) for t in tasks]
    else:
        ctx = mp.get_context('spawn')
        with ctx.Pool(args.workers) as pool:
            results = []
            for row in pool.imap_unordered(quantize_layer_worker, tasks):
                print('done layer', row, flush=True)
                results.append(row)
    out = {'results': results, 'elapsed_unix': time.time()}
    summary_path = Path(args.outdir) / f'quantize-summary-{args.format}-{args.method}.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {summary_path}')
    return 0


def cmd_verify(args):
    reader = ExpertPackReader(args.pack)
    man = load_manifest(args.manifest)
    ids = sorted(reader.entries)
    if args.experts:
        wanted = parse_int_list(args.experts)
        ids = [e for e in ids if e in wanted]
    if args.limit:
        ids = ids[:args.limit]
    rows = []
    for e in ids:
        qm1, qm2 = reader.expert(e)
        w1, w2 = load_checkpoint_expert(man, reader.checkpoint_sublayer, e, reader.layer_kind)
        s1 = error_stats_matrix(w1, qm1.dequant())
        s2 = error_stats_matrix(w2, qm2.dequant())
        rows.append({'expert': e, 'w1_rel_fro': s1['rel_fro'], 'w2_rel_fro': s2['rel_fro'],
                     'w1_max_abs': s1['max_abs'], 'w2_max_abs': s2['max_abs']})
    result = {
        'pack': str(args.pack),
        'experts_checked': len(rows),
        'w1_rel_fro_mean': float(np.mean([r['w1_rel_fro'] for r in rows])) if rows else 0.0,
        'w2_rel_fro_mean': float(np.mean([r['w2_rel_fro'] for r in rows])) if rows else 0.0,
        'w1_rel_fro_max': float(np.max([r['w1_rel_fro'] for r in rows])) if rows else 0.0,
        'w2_rel_fro_max': float(np.max([r['w2_rel_fro'] for r in rows])) if rows else 0.0,
        'per_expert': rows,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)
    return 0


def cmd_selftest(args):
    rng = np.random.default_rng(1234)
    for bits in (2, 3, 4):
        group = {2: 64, 3: 32, 4: 32}[bits]
        cols = group * 2
        codes = rng.integers(0, 1 << bits, size=(5, cols), dtype=np.uint8)
        packed = pack_codes(codes, bits, group)
        back = unpack_codes(packed, 5, cols, bits, group)
        if not np.array_equal(codes, back):
            raise AssertionError(f'{bits}-bit pack roundtrip failed')
    sc = np.array([[0.0, 0.125, 3.0, -0.75]], dtype=np.float32)
    if not np.allclose(decode_scales(encode_scales(sc, 'f16'), 'f16'), sc, atol=2e-3):
        raise AssertionError('f16 scale roundtrip failed')
    x = rng.normal(size=(7, 64)).astype(np.float32) * 0.02
    fmt = parse_format('q2nz-g64-f16')
    qm = quantize_matrix_rtn(x, fmt, scale_mode='ls')
    dq = qm.dequant()
    if dq.shape != x.shape or not np.isfinite(dq).all():
        raise AssertionError('matrix quantization shape/finite failure')
    rec = serialize_expert_record(3, quantize_matrix_rtn(np.zeros((W1_ROWS, W1_COLS), np.float32), fmt),
                                  quantize_matrix_rtn(np.zeros((W2_ROWS, W2_COLS), np.float32), fmt),
                                  'rtn-ls')
    a, b = parse_expert_record(np.frombuffer(rec, dtype=np.uint8))
    if a.rows != W1_ROWS or b.cols != W2_COLS:
        raise AssertionError('expert record parse shape failure')
    print('quant_experts selftest PASS')
    return 0


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('capture-calibration', help='capture real MoE latent activations for all trunk MoE blocks')
    c.add_argument('--out', default=str(DEFAULT_CALIBRATION))
    c.add_argument('--tokens-per-sequence', type=int, default=0)
    c.set_defaults(func=cmd_capture)

    q = sub.add_parser('quantize', help='quantize trunk experts into NCQ1 layer packs')
    q.add_argument('--format', required=True, choices=sorted(FORMAT_PROFILES))
    q.add_argument('--method', default='rtn-ls', choices=sorted(METHOD_IDS))
    q.add_argument('--calibration', default=str(DEFAULT_CALIBRATION))
    q.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    q.add_argument('--outdir', default=str(DEFAULT_OUT_DIR))
    q.add_argument('--blocks', default='all', help='all or comma-separated runtime MoE block indices')
    q.add_argument('--experts', default='', help='comma-separated expert ids; default first --expert-limit ids')
    q.add_argument('--expert-limit', type=int, default=EXPERTS_PER_LAYER)
    q.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    q.add_argument('--percdamp', type=float, default=0.03)
    q.add_argument('--scale-mode', default='ls', choices=['ls', 'amax'])
    q.add_argument('--background-weight', type=float, default=0.25)
    q.add_argument('--verify-rows', type=int, default=8)
    q.add_argument('--progress-every', type=int, default=32)
    q.set_defaults(func=cmd_quantize)

    v = sub.add_parser('verify', help='verify checkpoint roundtrip error stats for a pack')
    v.add_argument('pack')
    v.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    v.add_argument('--experts', default='')
    v.add_argument('--limit', type=int, default=0)
    v.add_argument('--out', default='')
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser('selftest', help='codec and container self-test')
    s.set_defaults(func=cmd_selftest)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
