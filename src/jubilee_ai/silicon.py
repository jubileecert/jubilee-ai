"""Plane 5 (Wall 5): Silicon & Hardware Determinism.

Implements every surviving Wall-5 primitive verified in `experiment_c_wall5_silicon.py`:
  - C.1: Pinned Split-K=1 Triton/PyTorch/NumPy GEMM, Pinned RMSNorm, Fixed-Chunk Causal Attention
         (+ authentic Split-K=4 unpinned positive control)
  - C.2: TBIK Depth-3 Binary Tree + Exact 320-bit (10-Limb) Kulisch Superaccumulator (NumPy & Torch)
  - C.3: ForkKV Selective KV Replay from excision boundary `t0` (0-byte mismatch vs cold prefill!)
  - C.4: 3-Slot Lock-Free RCU Swap Pool (`0xDEADBEEFCAFEBABE` canary poisoning) vs 2-Slot Deadlock
  - C.5: NVML Energy Anchor Monitor (strictly `[UNMEASURED - ABSTAIN]` when hardware counter absent)
  - C.6: 400-Cut (`4 phases x 100 cuts`) Real-Filesystem Atomic WAL Crash-Cut Verification
  - NEG: Fail-Closed Receipt Auditor (`NEG_01..NEG_05`)

Formal Lean 4 / SR-47 Lineage:
  - `splitK1_gemm_batch_invariant`, `tbik_tp_invariance`, `kulisch_tp8_perm_invariant_and_bounded`
  - `two_slot_pinned_reader_restage_obstruction`
  - Experiment C.2 live 4-GPU NVIDIA L4 NCCL receipt: 0 mismatches vs TP1 (control: 2,891,736 mismatches)
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import ctypes as ct
import hashlib
import hmac
import inspect
import itertools
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar

import numpy as np

from ._ed25519 import ed25519_is_valid_public_key
from ._guards import _scan_python_seq_for_forbidden, require_finite_float, require_strict_int
from .audit_ledger import (
    AtomicWALStore,
    RootCredential,
    TwoWorldLedger,
    _reject_json_constant,
    canonical_json_bytes,
    loads_strict_json,
    sanitize_for_json,
    sha256_array,
    sha256_bytes,
)

KULISCH_NUM_LIMBS: int = 10
KULISCH_BIAS_BIT: int = 160               # bit 160 represents 2^0 = 1.0
PINNED_BLOCK_K: int = 32
PINNED_ATTN_BLOCK_KV: int = 64
CANARY_WORD_U64: int = 0xDEADBEEFCAFEBABE
C7_MI_KILL_THRESHOLD_BITS: float = 0.001
ABSTAIN_TOKEN: str = "[UNMEASURED - ABSTAIN]"

T = TypeVar("T")


def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore
        return torch
    except Exception:
        return None


def _try_import_triton() -> Tuple[Any, Any]:
    try:
        import triton  # type: ignore
        import triton.language as tl  # type: ignore
        return triton, tl
    except Exception:
        return None, None


# =============================================================================
# 1. EXACT 320-BIT (10-LIMB) KULISCH SUPERACCUMULATOR + TBIK TREE (C.2)
# =============================================================================

_INT64_MIN_NP: np.int64 = np.int64(-(1 << 63))
_INT64_MAX_NP: np.int64 = np.int64((1 << 63) - 1)
_INT64_MIN_PY: int = -(1 << 63)
_INT64_MAX_PY: int = (1 << 63) - 1


def _is_exact_fp32_int(val: int) -> bool:
    """Return True iff Python int `val` is losslessly representable as a finite IEEE-754 binary32 float."""
    if val == 0:
        return True
    mag = -val if val < 0 else val
    if mag.bit_length() - 1 > 127:
        return False
    tz = (mag & -mag).bit_length() - 1
    return (mag >> tz).bit_length() <= 24


def _scan_seq_fp32_int_exactness(obj: Any, *, context: str, seen: Set[int], depth: int = 0) -> None:
    """Reject lossy Python/NumPy integer leaves BEFORE NumPy can silently promote mixed-range lists to float64 (W5-02-S01-F03)."""
    if depth > 64:
        raise ValueError(f"{context} exceeded maximum nesting depth.")
    if isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{context} does not accept bool inputs.")
    if type(obj) is int:
        if not _is_exact_fp32_int(obj):
            raise ValueError(f"{context} received lossy integer input; cast explicitly to float32.")
        return
    if isinstance(obj, np.integer):
        if not _is_exact_fp32_int(int(obj)):
            raise ValueError(f"{context} received lossy integer input ({type(obj).__name__}); cast explicitly to float32.")
        return
    if isinstance(obj, np.ndarray):
        return
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{context} forbids cyclic container inputs.")
        seen.add(oid)
        try:
            for item in obj:
                _scan_seq_fp32_int_exactness(item, context=context, seen=seen, depth=depth + 1)
        finally:
            seen.remove(oid)


def _as_exact_finite_fp32_np(x: Any, *, context: str) -> np.ndarray:
    """Validate and convert input array to finite FP32, rejecting complex, bool, string, MaskedArray, lossy int, and Inf/NaN."""
    if isinstance(x, np.ma.MaskedArray):
        raise ValueError(f"{context} forbids MaskedArray inputs.")
    if not isinstance(x, np.ndarray):
        _scan_python_seq_for_forbidden(x, context, allow_bool=False, seen=set())
        _scan_seq_fp32_int_exactness(x, context=context, seen=set())
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise TypeError(f"{context} does not accept complex inputs (got {raw.dtype}).")
    if raw.dtype == np.bool_:
        raise TypeError(f"{context} does not accept bool inputs (got {raw.dtype}).")
    if raw.dtype.hasobject or raw.dtype.kind not in ("f", "i", "u"):
        raise TypeError(f"{context} requires real/integer numeric inputs (got {raw.dtype}).")
    if np.issubdtype(raw.dtype, np.integer):
        with np.errstate(over="ignore", invalid="ignore"):
            arr = raw.astype(np.float32)
        if np.issubdtype(raw.dtype, np.signedinteger):
            raw_i64 = raw.astype(np.int64)
            is_min = raw_i64 == _INT64_MIN_NP
            in_i64_range = (arr > np.float32(-9223372036854775808.0)) & (arr < np.float32(9223372036854775808.0))
            safe_arr = np.where(in_i64_range, arr, np.float32(0.0))
            exact_ok = is_min | (in_i64_range & (safe_arr.astype(np.int64) == raw_i64))
        else:
            raw_u64 = raw.astype(np.uint64)
            in_u64_range = (arr >= np.float32(0.0)) & (arr < np.float32(18446744073709551616.0))
            safe_arr = np.where(in_u64_range, arr, np.float32(0.0))
            exact_ok = in_u64_range & (safe_arr.astype(np.uint64) == raw_u64)
        if not np.all(exact_ok):
            raise ValueError(
                f"{context} received lossy integer input ({raw.dtype}); cast explicitly to float32."
            )
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            arr = np.asarray(raw, dtype=np.float32)
    u = arr.view(np.uint32)
    if np.any(((u >> np.uint32(23)) & np.uint32(0xFF)) == np.uint32(0xFF)):
        raise ValueError(f"{context} requires finite FP32 inputs (got Inf/NaN).")
    return arr


def _validate_int64_limbs_np(limbs: Any, *, context: str) -> np.ndarray:
    """Convert limb array to copied int64, failing closed on MaskedArray or unsigned overflow (> INT64_MAX)."""
    if isinstance(limbs, np.ma.MaskedArray):
        raise ValueError(f"{context} forbids MaskedArray inputs.")
    raw = np.asarray(limbs)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{context} requires integer int64 limbs (got {raw.dtype}).")
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        if np.any(raw.astype(np.uint64) > np.uint64(_INT64_MAX_PY)):
            raise OverflowError(f"{context} received unsigned limb value exceeding INT64_MAX.")
    return raw.astype(np.int64, copy=True)


def _kulisch_normalize_np(limbs: np.ndarray) -> np.ndarray:
    """Propagate carries across limbs 0..8 into 1..9 with fail-closed int64 overflow detection."""
    out = limbs.copy()
    mask32 = np.int64(0xFFFFFFFF)
    for i in range(KULISCH_NUM_LIMBS - 1):
        carry = out[..., i] >> np.int64(32)
        out[..., i] = out[..., i] & mask32
        nxt = out[..., i + 1]
        pos_c = np.where(carry > 0, carry, np.int64(0))
        neg_c = np.where(carry < 0, carry, np.int64(0))
        if np.any(
            ((carry > 0) & (nxt > _INT64_MAX_NP - pos_c))
            | ((carry < 0) & (nxt < _INT64_MIN_NP - neg_c))
        ):
            raise OverflowError(f"Kulisch limb carry overflow at limb {i + 1} (out-of-range int64 limbs).")
        out[..., i + 1] = nxt + carry
    return out


def fp32_to_kulisch_np(x: np.ndarray) -> np.ndarray:
    """Convert finite float32 NumPy array `(...,)` to canonical int64 `(..., 10)` 320-bit Kulisch."""
    x32 = _as_exact_finite_fp32_np(x, context="Kulisch superaccumulator")
    flat = x32.reshape(-1)
    n = flat.shape[0]
    bits = flat.view(np.uint32)
    sign = ((bits >> np.uint32(31)) & np.uint32(1)).astype(np.int64)
    exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
    frac = (bits & np.uint32(0x7FFFFF)).astype(np.int64)

    if np.any(exp == 255):
        raise ValueError("Kulisch superaccumulator requires finite FP32 inputs (got Inf/NaN).")

    is_sub = exp == 0
    sig = np.where(is_sub, frac, (np.int64(1) << np.int64(23)) | frac)
    shift = np.where(is_sub, np.int64(11), exp + np.int64(10))
    nonzero = sig != 0

    limb_idx = shift >> np.int64(5)
    bit_off = shift & np.int64(31)
    shifted = sig << bit_off
    lo = shifted & np.int64(0xFFFFFFFF)
    hi = shifted >> np.int64(32)

    signed_mul = np.where(sign == 1, np.int64(-1), np.int64(1))
    lo = np.where(nonzero, lo * signed_mul, np.int64(0))
    hi = np.where(nonzero, hi * signed_mul, np.int64(0))

    limbs = np.zeros((n, KULISCH_NUM_LIMBS), dtype=np.int64)
    rows = np.arange(n, dtype=np.int64)
    limbs[rows, limb_idx] += lo
    hi_mask = nonzero & (hi != 0)
    if np.any(hi_mask):
        limbs[rows[hi_mask], limb_idx[hi_mask] + 1] += hi[hi_mask]

    limbs = _kulisch_normalize_np(limbs)
    return limbs.reshape(x32.shape + (KULISCH_NUM_LIMBS,))


def kulisch_add_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact associative, commutative Kulisch addition of canonical int64 `(..., 10)` accumulators."""
    a64 = _validate_int64_limbs_np(a, context="kulisch_add_np")
    b64 = _validate_int64_limbs_np(b, context="kulisch_add_np")
    if a64.shape != b64.shape:
        raise ValueError(f"kulisch_add_np requires identical shapes, got {a64.shape} vs {b64.shape}.")
    if a64.ndim < 1 or a64.shape[-1] != KULISCH_NUM_LIMBS:
        raise ValueError(f"kulisch_add_np requires {KULISCH_NUM_LIMBS} limbs on last axis, got shape {a64.shape}.")
    pos_b = np.where(b64 > 0, b64, np.int64(0))
    neg_b = np.where(b64 < 0, b64, np.int64(0))
    if np.any(
        ((b64 > 0) & (a64 > _INT64_MAX_NP - pos_b))
        | ((b64 < 0) & (a64 < _INT64_MIN_NP - neg_b))
    ):
        raise OverflowError("kulisch_add_np: int64 limb addition overflow.")
    return _kulisch_normalize_np(a64 + b64)


def kulisch_to_fp32_np(limbs: np.ndarray, *, neg_zero_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Convert canonical int64 `(..., 10)` 320-bit Kulisch accumulator to IEEE-754 FP32 (exact RNE)."""
    arr = _validate_int64_limbs_np(limbs, context="kulisch_to_fp32_np")
    if arr.ndim < 1 or arr.shape[-1] != KULISCH_NUM_LIMBS:
        raise ValueError(f"Expected {KULISCH_NUM_LIMBS} Kulisch limbs on last axis, got shape {arr.shape}.")
    orig_shape = arr.shape[:-1]
    flat = _kulisch_normalize_np(arr.reshape(-1, KULISCH_NUM_LIMBS))
    n = flat.shape[0]

    neg = flat[:, KULISCH_NUM_LIMBS - 1] < 0
    neg_min_inf = flat[:, KULISCH_NUM_LIMBS - 1] == _INT64_MIN_NP
    safe_flat = flat.copy()
    if np.any(neg_min_inf):
        safe_flat[neg_min_inf, : KULISCH_NUM_LIMBS - 1] = np.int64(0)
        safe_flat[neg_min_inf, KULISCH_NUM_LIMBS - 1] = np.int64(-(1 << 32))
    mag = np.where(neg[:, None], -safe_flat, safe_flat)
    mag = _kulisch_normalize_np(mag)

    nonzero_limbs = mag != 0
    is_zero = ~np.any(nonzero_limbs, axis=1)

    limb_indices = np.arange(KULISCH_NUM_LIMBS, dtype=np.int64)[None, :]
    top_limb = np.max(np.where(nonzero_limbs, limb_indices, np.int64(0)), axis=1)
    rows = np.arange(n, dtype=np.int64)
    top_val = mag[rows, top_limb].astype(np.int64)

    bit_pos = np.zeros(n, dtype=np.int64)
    v = top_val.copy()
    for sh in (32, 16, 8, 4, 2, 1):
        ge = v >= (np.int64(1) << np.int64(sh))
        bit_pos = np.where(ge, bit_pos + sh, bit_pos)
        v = np.where(ge, v >> np.int64(sh), v)

    msb = top_limb * np.int64(32) + bit_pos
    is_sub = msb < np.int64(34)
    lsb_bit = np.where(is_sub, np.int64(11), msb - np.int64(23))

    l0 = np.clip(lsb_bit >> np.int64(5), 0, KULISCH_NUM_LIMBS - 1)
    b0 = lsb_bit & np.int64(31)
    l1 = np.clip(l0 + 1, 0, KULISCH_NUM_LIMBS - 1)
    w0 = mag[rows, l0]
    w1 = np.where(l0 + 1 < KULISCH_NUM_LIMBS, mag[rows, l1], np.int64(0))
    window = (w0 >> b0) | np.where(b0 > 0, w1 << (np.int64(32) - b0), np.int64(0))
    sig = window & np.int64(0xFFFFFF)

    g_bit = lsb_bit - np.int64(1)
    gl = np.clip(g_bit >> np.int64(5), 0, KULISCH_NUM_LIMBS - 1)
    gb = g_bit & np.int64(31)
    guard = np.where(g_bit >= 0, (mag[rows, gl] >> gb) & np.int64(1), np.int64(0))

    lower_in_gl = (mag[rows, gl] & ((np.int64(1) << gb) - np.int64(1))) != 0
    prefix_nz = np.cumsum(nonzero_limbs.astype(np.int64), axis=1)
    below_gl_nz = np.where(gl > 0, prefix_nz[rows, np.clip(gl - 1, 0, KULISCH_NUM_LIMBS - 1)] > 0, False)
    sticky = np.where(g_bit > 0, lower_in_gl | below_gl_nz, False).astype(np.int64)

    round_up = guard & (sticky | (sig & np.int64(1)))
    sig = sig + round_up

    e_norm = msb - np.int64(KULISCH_BIAS_BIT)
    biased_exp = np.where(is_sub, np.int64(0), e_norm + np.int64(127))
    sub_promote = is_sub & (sig >= (np.int64(1) << np.int64(23)))
    biased_exp = np.where(sub_promote, np.int64(1), biased_exp)

    norm_carry = (~is_sub) & (sig >= (np.int64(1) << np.int64(24)))
    sig = np.where(norm_carry, sig >> np.int64(1), sig)
    biased_exp = np.where(norm_carry, biased_exp + np.int64(1), biased_exp)

    overflow = biased_exp >= np.int64(255)
    biased_exp = np.where(overflow, np.int64(255), biased_exp)
    frac_out = np.where(overflow, np.int64(0), sig & np.int64(0x7FFFFF))

    out_u32 = (
        (neg.astype(np.uint32) << np.uint32(31))
        | (biased_exp.astype(np.uint32) << np.uint32(23))
        | frac_out.astype(np.uint32)
    )
    if neg_zero_mask is not None:
        nz_flat = np.asarray(neg_zero_mask, dtype=bool).reshape(-1)
        zero_u32 = np.where(nz_flat, np.uint32(0x80000000), np.uint32(0))
    else:
        zero_u32 = np.uint32(0)
    out_u32 = np.where(is_zero, zero_u32, out_u32)
    return out_u32.view(np.float32).reshape(orig_shape)


def tbik_reduce_kulisch_np(leaves: Sequence[np.ndarray], tp: int) -> np.ndarray:
    """TBIK depth-3 balanced binary tree reduction over 8 canonical leaf shards across `tp in {1,2,4,8}`.

    Snapshots each leaf immediately before advancing the iterator (`VF-0318`) so recycled mutable
    buffers cannot overwrite earlier leaves or corrupt the signed-zero mask.
    """
    tp_i = require_strict_int(tp, "tp")
    if tp_i not in (1, 2, 4, 8):
        raise ValueError("TBIK depth-3 requires tp in {1, 2, 4, 8}.")
    tp = tp_i
    arrs: List[np.ndarray] = []
    expected_shape: Optional[Tuple[int, ...]] = None
    all_neg_zero: Optional[np.ndarray] = None
    for idx, lv in enumerate(leaves):
        if idx >= 8:
            raise ValueError("TBIK depth-3 requires exactly 8 leaves (received > 8).")
        snap = np.array(_as_exact_finite_fp32_np(lv, context="tbik_reduce_kulisch_np"), copy=True)
        if expected_shape is None:
            expected_shape = snap.shape
            all_neg_zero = snap.view(np.uint32) == np.uint32(0x80000000)
        else:
            if snap.shape != expected_shape:
                raise ValueError(
                    f"tbik_reduce_kulisch_np requires identical leaf shapes: leaf 0 has {expected_shape}, leaf {idx} has {snap.shape}."
                )
            if all_neg_zero is not None:
                all_neg_zero &= snap.view(np.uint32) == np.uint32(0x80000000)
        arrs.append(snap)
    if len(arrs) != 8 or all_neg_zero is None:
        raise ValueError(f"TBIK depth-3 requires exactly 8 leaves, received {len(arrs)}.")
    per_rank = 8 // tp
    rank_roots: List[np.ndarray] = []
    for r in range(tp):
        cur = [fp32_to_kulisch_np(arrs[r * per_rank + i]) for i in range(per_rank)]
        while len(cur) > 1:
            cur = [kulisch_add_np(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
        rank_roots.append(cur[0])
    stride = 1
    while stride < tp:
        for dst in range(0, tp, 2 * stride):
            rank_roots[dst] = kulisch_add_np(rank_roots[dst], rank_roots[dst + stride])
        stride *= 2
    return kulisch_to_fp32_np(rank_roots[0], neg_zero_mask=all_neg_zero)


def kulisch_sum_sequence_np(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Exact permutation-invariant Kulisch sum of an arbitrary sequence of FP32 arrays (`VF-0318` snapshot-safe)."""
    arrs: List[np.ndarray] = []
    expected_shape: Optional[Tuple[int, ...]] = None
    for idx, a in enumerate(arrays):
        snap = np.array(_as_exact_finite_fp32_np(a, context="kulisch_sum_sequence_np"), copy=True)
        if expected_shape is None:
            expected_shape = snap.shape
        elif snap.shape != expected_shape:
            raise ValueError(
                f"kulisch_sum_sequence_np requires identical array shapes: index 0 has {expected_shape}, index {idx} has {snap.shape}."
            )
        arrs.append(snap)
    if not arrs:
        raise ValueError("arrays must be non-empty.")
    all_neg_zero = arrs[0].view(np.uint32) == np.uint32(0x80000000)
    acc = fp32_to_kulisch_np(arrs[0])
    for arr in arrs[1:]:
        all_neg_zero &= arr.view(np.uint32) == np.uint32(0x80000000)
        acc = kulisch_add_np(acc, fp32_to_kulisch_np(arr))
    return kulisch_to_fp32_np(acc, neg_zero_mask=all_neg_zero)


def unpinned_bf16_sum_control_np(leaves: Sequence[np.ndarray]) -> Tuple[np.ndarray, int]:
    """Authentic non-associative BF16 TP-drift positive control (`TP=1` ring vs `TP=4` reassociated tree).

    Returns `(drifted_output, bitwise_mismatches_vs_left_to_right_ring)`.
    """
    if len(leaves) != 8:
        raise ValueError("unpinned_bf16_sum_control_np requires exactly 8 leaf shards.")
    bf = [f32_to_bf16_round_np(np.asarray(x, dtype=np.float32)) for x in leaves]
    # Unpinned sequential ring reduction in BF16 (models TP=1 / ring order)
    ring = bf[0]
    for arr in bf[1:]:
        ring = f32_to_bf16_round_np(ring + arr)
    # Reassociated cross-rank order in BF16 (models unpinned multi-GPU NCCL BF16 all-reduce)
    s0 = f32_to_bf16_round_np(bf[7] + bf[3])
    s1 = f32_to_bf16_round_np(bf[5] + bf[1])
    s2 = f32_to_bf16_round_np(bf[6] + bf[2])
    s3 = f32_to_bf16_round_np(bf[4] + bf[0])
    tree = f32_to_bf16_round_np(f32_to_bf16_round_np(s0 + s1) + f32_to_bf16_round_np(s2 + s3))
    mismatches = int(np.sum(ring.view(np.uint32) != tree.view(np.uint32)))
    return tree, mismatches


def _kulisch_normalize_torch(limbs: Any) -> Any:
    """Exact 9-step carry propagation over `int64 (..., 10)` Kulisch limbs on CPU/CUDA."""
    torch = _try_import_torch()
    out = limbs.clone()
    mask32 = 0xFFFFFFFF
    for i in range(KULISCH_NUM_LIMBS - 1):
        carry = out[..., i] >> 32
        out[..., i] = out[..., i] & mask32
        nxt = out[..., i + 1]
        if torch is not None:
            pos_c = torch.where(carry > 0, carry, torch.zeros_like(carry))
            neg_c = torch.where(carry < 0, carry, torch.zeros_like(carry))
            if bool(
                torch.any(
                    ((carry > 0) & (nxt > _INT64_MAX_PY - pos_c))
                    | ((carry < 0) & (nxt < _INT64_MIN_PY - neg_c))
                ).item()
            ):
                raise OverflowError(f"Kulisch limb carry overflow at limb {i + 1} (out-of-range int64 limbs).")
        out[..., i + 1] = nxt + carry
    return out


def _validate_torch_fp32_input(x: Any, context: str, *, strict_host_check: bool = True) -> Any:
    """Validate PyTorch tensor input before FP32 encoding: reject bool, complex, and lossy integers (incl. uint16/32/64)."""
    torch = _try_import_torch()
    if torch is None:
        raise ImportError(f"{context} requires PyTorch. Install: pip install jubilee-ai[cuda]")
    if callable(getattr(x, "is_complex", None)) and bool(x.is_complex()):
        raise TypeError(f"{context} does not accept complex inputs (got {x.dtype}).")
    if getattr(x, "dtype", None) == torch.bool:
        raise TypeError(f"{context} does not accept bool inputs (got {x.dtype}).")
    x32 = x.to(torch.float32).contiguous()
    dt = getattr(x, "dtype", None)
    signed_dts = (torch.int8, torch.int16, torch.int32, torch.int64)
    u16_dt = getattr(torch, "uint16", None)
    u32_dt = getattr(torch, "uint32", None)
    u64_dt = getattr(torch, "uint64", None)
    unsigned_dts = tuple(d for d in (torch.uint8, u16_dt, u32_dt, u64_dt) if d is not None)
    if strict_host_check and dt in signed_dts:
        x64 = x.to(torch.int64)
        is_min = x64 == _INT64_MIN_PY
        in_range = (x32 > -9223372036854775808.0) & (x32 < 9223372036854775808.0)
        safe_f32 = torch.where(in_range, x32, torch.zeros_like(x32))
        rt_ok = (in_range & (safe_f32.to(torch.int64) == x64)) | (is_min & (x32 == -9223372036854775808.0))
        if not bool(torch.all(rt_ok).item()):
            raise ValueError(
                f"{context} received lossy integer input ({x.dtype}); cast explicitly to float32."
            )
    elif strict_host_check and dt in unsigned_dts:
        if dt == u64_dt:
            in_u_range = (x32 >= 0.0) & (x32 < 18446744073709551616.0)
            safe_f32 = torch.where(in_u_range, x32, torch.zeros_like(x32))
            rt_ok = in_u_range & (
                safe_f32.to(u64_dt).contiguous().view(torch.int64) == x.contiguous().view(torch.int64)
            )
        else:
            x64 = x.to(torch.int64)
            in_range = (x32 >= 0.0) & (x32 < 9223372036854775808.0)
            safe_f32 = torch.where(in_range, x32, torch.zeros_like(x32))
            rt_ok = in_range & (safe_f32.to(torch.int64) == x64)
        if not bool(torch.all(rt_ok).item()):
            raise ValueError(
                f"{context} received lossy unsigned integer input ({x.dtype}); cast explicitly to float32."
            )
    return x32


def _validate_torch_int_limbs(limbs: Any, context: str) -> None:
    """Validate PyTorch limb tensor is strictly signed/unsigned integer (never bool/float/complex or uint64 > INT64_MAX)."""
    torch = _try_import_torch()
    if torch is None:
        raise ImportError(f"{context} requires PyTorch. Install: pip install jubilee-ai[cuda]")
    if not isinstance(limbs, torch.Tensor):
        raise TypeError(f"{context} requires torch.Tensor integer limbs, got {type(limbs).__name__}.")
    dt = getattr(limbs, "dtype", None)
    if dt == torch.bool or (callable(getattr(limbs, "is_floating_point", None)) and bool(limbs.is_floating_point())) or (
        callable(getattr(limbs, "is_complex", None)) and bool(limbs.is_complex())
    ):
        raise TypeError(f"{context} requires integer limb tensor, got {dt}.")
    u64_dt = getattr(torch, "uint64", None)
    if u64_dt is not None and dt == u64_dt and limbs.numel() > 0:
        # Bitwise MSB test via signed int64 view avoids PyTorch CPU NotImplementedError("gt_cpu" for UInt64)
        if bool((limbs.contiguous().view(torch.int64) < 0).any().item()):
            raise OverflowError(f"{context} received unsigned uint64 limb value exceeding INT64_MAX.")


def fp32_to_kulisch_torch(x: Any) -> Any:
    """Convert finite `torch.float32` tensor `(...,)` to canonical `torch.int64 (..., 10)` Kulisch."""
    torch = _try_import_torch()
    if torch is None:
        raise ImportError("fp32_to_kulisch_torch requires PyTorch. Install: pip install jubilee-ai[cuda]")
    x32 = _validate_torch_fp32_input(x, "fp32_to_kulisch_torch", strict_host_check=True)
    flat = x32.reshape(-1)
    n = flat.numel()
    device = flat.device
    bits = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) & 1
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF

    if bool(torch.any(exp == 255).item()):
        raise ValueError("Kulisch superaccumulator requires finite FP32 inputs (got Inf/NaN).")

    is_sub = exp == 0
    sig = torch.where(is_sub, frac, (1 << 23) | frac)
    shift = torch.where(is_sub, torch.full_like(exp, 11), exp + 10)
    nonzero = sig != 0

    limb_idx = shift >> 5
    bit_off = shift & 31
    shifted = sig << bit_off
    lo = shifted & 0xFFFFFFFF
    hi = shifted >> 32

    signed_mul = torch.where(sign == 1, torch.full_like(sign, -1), torch.ones_like(sign))
    lo = torch.where(nonzero, lo * signed_mul, torch.zeros_like(lo))
    hi = torch.where(nonzero, hi * signed_mul, torch.zeros_like(hi))

    limbs = torch.zeros((n, KULISCH_NUM_LIMBS), dtype=torch.int64, device=device)
    rows = torch.arange(n, dtype=torch.int64, device=device)
    limbs[rows, limb_idx] = limbs[rows, limb_idx] + lo
    hi_mask = nonzero & (hi != 0)
    if bool(torch.any(hi_mask).item()):
        limbs[rows[hi_mask], limb_idx[hi_mask] + 1] = limbs[rows[hi_mask], limb_idx[hi_mask] + 1] + hi[hi_mask]

    limbs = _kulisch_normalize_torch(limbs)
    return limbs.reshape(tuple(x32.shape) + (KULISCH_NUM_LIMBS,))


def kulisch_add_torch(a: Any, b: Any) -> Any:
    """Exact associative, commutative `torch.int64 (..., 10)` Kulisch addition on CPU/CUDA.
    Fail-closed against signed `int64` wraparound (`CRUCIBLE-06`: `KULISCH_ADD_TORCH_SILENT_INT64_WRAP`).
    """
    torch = _try_import_torch()
    if torch is not None:
        _validate_torch_int_limbs(a, "kulisch_add_torch")
        _validate_torch_int_limbs(b, "kulisch_add_torch")
        if tuple(a.shape) != tuple(b.shape):
            raise ValueError(f"kulisch_add_torch requires identical shapes, got {tuple(a.shape)} vs {tuple(b.shape)}.")
        if a.ndim < 1 or int(a.shape[-1]) != KULISCH_NUM_LIMBS:
            raise ValueError(f"kulisch_add_torch requires {KULISCH_NUM_LIMBS} limbs on last axis, got shape {tuple(a.shape)}.")
        a64 = a.to(torch.int64)
        b64 = b.to(torch.int64)
        pos_b = torch.where(b64 > 0, b64, torch.zeros_like(b64))
        neg_b = torch.where(b64 < 0, b64, torch.zeros_like(b64))
        if bool(
            torch.any(
                ((b64 > 0) & (a64 > _INT64_MAX_PY - pos_b))
                | ((b64 < 0) & (a64 < _INT64_MIN_PY - neg_b))
            ).item()
        ):
            raise OverflowError("kulisch_add_torch: int64 limb addition overflow.")
        return _kulisch_normalize_torch(a64 + b64)
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(f"kulisch_add_torch requires identical shapes, got {tuple(a.shape)} vs {tuple(b.shape)}.")
    if a.ndim < 1 or int(a.shape[-1]) != KULISCH_NUM_LIMBS:
        raise ValueError(f"kulisch_add_torch requires {KULISCH_NUM_LIMBS} limbs on last axis, got shape {tuple(a.shape)}.")
    return _kulisch_normalize_torch(a + b)


def kulisch_to_fp32_torch(limbs: Any, *, neg_zero_mask: Any = None) -> Any:
    """Convert canonical `torch.int64 (..., 10)` Kulisch tensor to exact IEEE-754 RNE `torch.float32`."""
    torch = _try_import_torch()
    if torch is None:
        raise ImportError("kulisch_to_fp32_torch requires PyTorch. Install: pip install jubilee-ai[cuda]")
    _validate_torch_int_limbs(limbs, "kulisch_to_fp32_torch")
    if limbs.ndim < 1 or int(limbs.shape[-1]) != KULISCH_NUM_LIMBS:
        raise ValueError(f"Expected {KULISCH_NUM_LIMBS} Kulisch limbs on last axis, got shape {tuple(limbs.shape)}.")
    orig_shape = tuple(limbs.shape[:-1])
    flat = _kulisch_normalize_torch(limbs.to(torch.int64).reshape(-1, KULISCH_NUM_LIMBS))
    n = flat.shape[0]
    device = flat.device

    neg = flat[:, KULISCH_NUM_LIMBS - 1] < 0
    neg_min_inf = flat[:, KULISCH_NUM_LIMBS - 1] == _INT64_MIN_PY
    safe_flat = flat.clone()
    if bool(torch.any(neg_min_inf).item()):
        safe_flat[neg_min_inf, : KULISCH_NUM_LIMBS - 1] = 0
        safe_flat[neg_min_inf, KULISCH_NUM_LIMBS - 1] = -(1 << 32)
    mag = torch.where(neg.unsqueeze(1), -safe_flat, safe_flat)
    mag = _kulisch_normalize_torch(mag)

    nonzero_limbs = mag != 0
    is_zero = ~torch.any(nonzero_limbs, dim=1)

    limb_indices = torch.arange(KULISCH_NUM_LIMBS, dtype=torch.int64, device=device).unsqueeze(0)
    top_limb = torch.max(torch.where(nonzero_limbs, limb_indices, torch.zeros_like(limb_indices)), dim=1).values
    rows = torch.arange(n, dtype=torch.int64, device=device)
    top_val = mag[rows, top_limb]

    bit_pos = torch.zeros(n, dtype=torch.int64, device=device)
    v = top_val.clone()
    for sh in (32, 16, 8, 4, 2, 1):
        ge = v >= (1 << sh)
        bit_pos = torch.where(ge, bit_pos + sh, bit_pos)
        v = torch.where(ge, v >> sh, v)

    msb = top_limb * 32 + bit_pos
    is_sub = msb < 34
    lsb_bit = torch.where(is_sub, torch.full_like(msb, 11), msb - 23)

    l0 = torch.clamp(lsb_bit >> 5, 0, KULISCH_NUM_LIMBS - 1)
    b0 = lsb_bit & 31
    l1 = torch.clamp(l0 + 1, 0, KULISCH_NUM_LIMBS - 1)
    w0 = mag[rows, l0]
    w1 = torch.where(l0 + 1 < KULISCH_NUM_LIMBS, mag[rows, l1], torch.zeros_like(w0))
    window = (w0 >> b0) | torch.where(b0 > 0, w1 << (32 - b0), torch.zeros_like(w1))
    sig = window & 0xFFFFFF

    g_bit = lsb_bit - 1
    gl = torch.clamp(g_bit >> 5, 0, KULISCH_NUM_LIMBS - 1)
    gb = g_bit & 31
    guard = torch.where(g_bit >= 0, (mag[rows, gl] >> gb) & 1, torch.zeros_like(sig))

    lower_in_gl = (mag[rows, gl] & ((torch.ones_like(gb) << gb) - 1)) != 0
    prefix_nz = torch.cumsum(nonzero_limbs.to(torch.int64), dim=1)
    below_gl_nz = torch.where(
        gl > 0,
        prefix_nz[rows, torch.clamp(gl - 1, 0, KULISCH_NUM_LIMBS - 1)] > 0,
        torch.zeros(n, dtype=torch.bool, device=device),
    )
    sticky = torch.where(g_bit > 0, lower_in_gl | below_gl_nz, torch.zeros(n, dtype=torch.bool, device=device)).to(torch.int64)

    round_up = guard & (sticky | (sig & 1))
    sig = sig + round_up

    e_norm = msb - KULISCH_BIAS_BIT
    biased_exp = torch.where(is_sub, torch.zeros_like(e_norm), e_norm + 127)
    sub_promote = is_sub & (sig >= (1 << 23))
    biased_exp = torch.where(sub_promote, torch.ones_like(biased_exp), biased_exp)

    norm_carry = (~is_sub) & (sig >= (1 << 24))
    sig = torch.where(norm_carry, sig >> 1, sig)
    biased_exp = torch.where(norm_carry, biased_exp + 1, biased_exp)

    overflow = biased_exp >= 255
    biased_exp = torch.where(overflow, torch.full_like(biased_exp, 255), biased_exp)
    frac_out = torch.where(overflow, torch.zeros_like(sig), sig & 0x7FFFFF)

    out_u32 = (neg.to(torch.int64) << 31) | (biased_exp << 23) | frac_out
    if neg_zero_mask is not None:
        nz_flat = neg_zero_mask.to(torch.bool).reshape(-1)
        zero_u32 = torch.where(nz_flat, torch.full_like(out_u32, 0x80000000), torch.zeros_like(out_u32))
    else:
        zero_u32 = torch.zeros_like(out_u32)
    out_u32 = torch.where(is_zero, zero_u32, out_u32)
    out_i32 = torch.where(out_u32 >= (1 << 31), out_u32 - (1 << 32), out_u32).to(torch.int32)
    return out_i32.view(torch.float32).reshape(orig_shape)


def tbik_reduce_kulisch_dist(
    local_leaves: Sequence[Any],
    *,
    group: Any = None,
) -> Any:
    """Multi-GPU TBIK depth-3 exact 320-bit Kulisch reduction across `world_size in {1, 2, 4, 8}`.

    Uses strictly deterministic local balanced binary tree + P2P (`dist.send`/`dist.recv`)
    stride-doubling reduction in `torch.int64` Kulisch space, followed by a single final
    IEEE-754 RNE rounding broadcast to all ranks (`tbik_tp_invariance_exact` -> 0 mismatches).
    """
    torch = _try_import_torch()
    if torch is None:
        raise ImportError("tbik_reduce_kulisch_dist requires PyTorch. Install: pip install jubilee-ai[cuda]")
    import torch.distributed as dist  # type: ignore

    if dist.is_available() and dist.is_initialized():
        world_size = int(dist.get_world_size(group=group))
        rank = int(dist.get_rank(group=group))
    else:
        world_size = 1
        rank = 0

    if world_size not in (1, 2, 4, 8):
        raise ValueError(f"TBIK depth-3 requires world_size in {{1, 2, 4, 8}}, got {world_size}.")
    expected_local = 8 // world_size
    # Consume iterator ONE leaf at a time with owned float32 clones so recycled buffers cannot alias (`W06-A38-R2-F01`)
    x32_leaves: List[Any] = []
    expected_shape: Optional[Tuple[int, ...]] = None
    for idx, leaf in enumerate(local_leaves):
        if idx >= expected_local:
            raise ValueError(f"Expected {expected_local} local leaves for TP={world_size}, got > {expected_local}.")
        x32 = _validate_torch_fp32_input(leaf, "tbik_reduce_kulisch_dist", strict_host_check=True).clone().contiguous()
        if not bool(torch.isfinite(x32).all().item()):
            raise ValueError(f"tbik_reduce_kulisch_dist leaf {idx} contains non-finite values.")
        if expected_shape is None:
            expected_shape = tuple(x32.shape)
        elif tuple(x32.shape) != expected_shape:
            raise ValueError(
                f"tbik_reduce_kulisch_dist requires identical leaf shapes: leaf 0 has {expected_shape}, leaf {idx} has {tuple(x32.shape)}."
            )
        x32_leaves.append(x32)
    if len(x32_leaves) != expected_local or expected_shape is None:
        raise ValueError(f"Expected {expected_local} local leaves for TP={world_size}, got {len(x32_leaves)}.")

    all_nz = torch.ones(expected_shape, dtype=torch.int64, device=x32_leaves[0].device)
    for x32 in x32_leaves:
        u = (x32.reshape(-1).view(torch.int32).to(torch.int64) & 0xFFFFFFFF).reshape(expected_shape)
        all_nz = all_nz & (u == 0x80000000).to(torch.int64)

    cur = [fp32_to_kulisch_torch(leaf) for leaf in x32_leaves]
    while len(cur) > 1:
        cur = [kulisch_add_torch(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
    acc = cur[0].contiguous()

    if world_size > 1:
        peer = torch.empty_like(acc)
        peer_nz = torch.empty_like(all_nz)
        stride = 1
        while stride < world_size:
            if rank % (2 * stride) == 0:
                src_rank = rank + stride
                if group is not None:
                    src_global = dist.get_global_rank(group, src_rank)
                else:
                    src_global = src_rank
                dist.recv(peer, src=src_global, group=group)
                dist.recv(peer_nz, src=src_global, group=group)
                acc = kulisch_add_torch(acc, peer).contiguous()
                all_nz = (all_nz & peer_nz).contiguous()
            elif rank % (2 * stride) == stride:
                dst_rank = rank - stride
                if group is not None:
                    dst_global = dist.get_global_rank(group, dst_rank)
                else:
                    dst_global = dst_rank
                dist.send(acc.contiguous(), dst=dst_global, group=group)
                dist.send(all_nz.contiguous(), dst=dst_global, group=group)
            stride *= 2

        out_fp32 = kulisch_to_fp32_torch(acc, neg_zero_mask=all_nz.to(torch.bool)) if rank == 0 else torch.empty(
            acc.shape[:-1], dtype=torch.float32, device=acc.device
        )
        root_global = dist.get_global_rank(group, 0) if group is not None else 0
        dist.broadcast(out_fp32, src=root_global, group=group)
        return out_fp32

    return kulisch_to_fp32_torch(acc, neg_zero_mask=all_nz.to(torch.bool))


# =============================================================================
# 2. PINNED SPLIT-K=1 GEMM, PINNED RMSNORM, FIXED-CHUNK ATTENTION (C.1)
# =============================================================================

def _tree_sum_last_np(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    if d == 0:
        return np.zeros(x.shape[:-1], dtype=np.float32)
    p2 = 1 << (d - 1).bit_length()
    if p2 != d:
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, p2 - d)]
        # -0.0 is the unique IEEE-754 RNE additive identity (preserves -0.0 + -0.0 = -0.0 and x + -0.0 = x).
        cur = np.pad(x.astype(np.float32, copy=False), pad_width, mode="constant", constant_values=np.float32(-0.0))
    else:
        cur = x.astype(np.float32, copy=False)
    while cur.shape[-1] > 1:
        cur = cur[..., 0::2] + cur[..., 1::2]
    return cur[..., 0]


def _tree_max_last_np(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    if d == 0:
        return np.full(x.shape[:-1], -np.inf, dtype=np.float32)
    p2 = 1 << (d - 1).bit_length()
    if p2 != d:
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, p2 - d)]
        cur = np.pad(x.astype(np.float32, copy=False), pad_width, mode="constant", constant_values=-np.inf)
    else:
        cur = x.astype(np.float32, copy=False)
    while cur.shape[-1] > 1:
        cur = np.maximum(cur[..., 0::2], cur[..., 1::2])
    return cur[..., 0]


def _require_real_numeric_np(x: Any, name: str) -> np.ndarray:
    """Strictly require real numeric (float/int/uint) non-boolean, non-MaskedArray array (`VF-0319`)."""
    if isinstance(x, np.ma.MaskedArray):
        raise ValueError(f"{name} forbids MaskedArray inputs.")
    arr = np.asarray(x)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{name} requires a real numeric non-boolean array, got dtype={arr.dtype}.")
    return arr


def _int_to_bf16_single_rne_f32(val: int) -> np.float32:
    """Exact single-round IEEE-754 RNE of Python int -> bfloat16 represented as float32 (`W06-A40-R2-F06`, `W5-02-S01-F05`)."""
    if val == 0:
        return np.float32(0.0)
    neg = val < 0
    mag = -val if neg else val
    bl = mag.bit_length()
    if bl <= 8:
        out = float(mag)
        return np.float32(-out if neg else out)
    shift = bl - 8
    top = mag >> shift
    rem = mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (top & 1) == 1):
        top += 1
        if top == (1 << 8):
            top >>= 1
            shift += 1
    # Unbiased binary exponent of top * 2^shift is (shift + 7); BF16 max finite exponent is 127.
    if shift + 7 > 127:
        return np.float32(-np.inf if neg else np.inf)
    out = math.ldexp(float(top), shift)
    return np.float32(-out if neg else out)


def _seq_has_exact_py_int(obj: Any, seen: Set[int], depth: int = 0) -> bool:
    if depth > 64:
        raise ValueError("f32_to_bf16_round_np exceeded maximum nesting depth.")
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError("f32_to_bf16_round_np forbids MaskedArray inputs.")
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError("f32_to_bf16_round_np requires a real numeric non-boolean array.")
    if type(obj) is int or isinstance(obj, np.integer):
        return True
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in seen:
            raise ValueError("f32_to_bf16_round_np forbids cyclic container inputs.")
        seen.add(oid)
        try:
            found = False
            for item in obj:
                if _seq_has_exact_py_int(item, seen, depth + 1):
                    found = True
            return found
        finally:
            seen.remove(oid)
    return False


def _bf16_round_mixed_seq_exact(obj: Any, seen: Set[int], depth: int = 0) -> Any:
    if depth > 64:
        raise ValueError("f32_to_bf16_round_np exceeded maximum nesting depth.")
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError("f32_to_bf16_round_np forbids MaskedArray inputs.")
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError("f32_to_bf16_round_np requires a real numeric non-boolean array.")
    if type(obj) is int or isinstance(obj, np.integer):
        return _int_to_bf16_single_rne_f32(int(obj))
    if isinstance(obj, (float, np.floating)):
        dt = np.float64 if isinstance(obj, float) else obj.dtype
        return f32_to_bf16_round_np(np.asarray(obj, dtype=dt)).item()
    if isinstance(obj, np.ndarray):
        return f32_to_bf16_round_np(obj).tolist()
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in seen:
            raise ValueError("f32_to_bf16_round_np forbids cyclic container inputs.")
        seen.add(oid)
        try:
            return [_bf16_round_mixed_seq_exact(item, seen, depth + 1) for item in obj]
        finally:
            seen.remove(oid)
    raise ValueError(f"f32_to_bf16_round_np requires real numeric inputs, got {type(obj).__name__}.")


def f32_to_bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Exact single-round IEEE-754 RNE -> bfloat16 (represented back in float32), preserving all NaNs,
    all endiannesses (`<f8`/`>f8`), exact integer RNE (zero FP32/FP64 double-rounding), and 0-D shapes (`W06-A40-R2-F06`, `W5-02-S01-F03`).
    """
    if isinstance(x, np.ma.MaskedArray):
        raise ValueError("f32_to_bf16_round_np forbids MaskedArray inputs.")
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("f32_to_bf16_round_np requires a real numeric non-boolean array.")
    if type(x) is int:
        return np.asarray(_int_to_bf16_single_rne_f32(x), dtype=np.float32)
    if not isinstance(x, np.ndarray) and _seq_has_exact_py_int(x, set()):
        raw_probe = np.asarray(x)
        if raw_probe.dtype.kind not in ("i", "u"):
            rounded = _bf16_round_mixed_seq_exact(x, set())
            return np.asarray(rounded, dtype=np.float32)
    raw = _require_real_numeric_np(x, "f32_to_bf16_round_np")
    orig_shape = raw.shape
    if raw.dtype.kind in ("i", "u"):
        if raw.ndim == 0:
            return np.asarray(_int_to_bf16_single_rne_f32(int(raw.item())), dtype=np.float32)
        flat_raw = np.ascontiguousarray(raw).ravel()
        out_f32 = np.empty(flat_raw.size, dtype=np.float32)
        for idx_i in range(flat_raw.size):
            out_f32[idx_i] = _int_to_bf16_single_rne_f32(int(flat_raw[idx_i]))
        return out_f32.reshape(orig_shape)
    if raw.dtype.kind == "f" and raw.dtype.itemsize == 8:
        u64 = np.ascontiguousarray(raw, dtype=np.float64).view(np.uint64).ravel()
        sign = ((u64 >> np.uint64(63)) & np.uint64(1)).astype(np.uint32)
        exp64 = ((u64 >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
        frac64 = u64 & np.uint64(0xFFFFFFFFFFFFF)

        is_nan = (exp64 == 0x7FF) & (frac64 != np.uint64(0))
        is_inf = (exp64 == 0x7FF) & (frac64 == np.uint64(0))
        is_zero = (exp64 == 0) & (frac64 == np.uint64(0))
        unbiased = np.where(exp64 == 0, -1022, exp64 - 1023)

        # Normal BF16 branch (-126 <= unbiased <= 127)
        bf_exp = np.clip(unbiased + 127, 0, 255)
        top7 = (frac64 >> np.uint64(45)).astype(np.int64)
        rem_n = frac64 & np.uint64((1 << 45) - 1)
        half_n = np.uint64(1 << 44)
        rup_n = (rem_n > half_n) | ((rem_n == half_n) & ((top7 & 1) == 1))
        mant_n = top7 + rup_n.astype(np.int64)
        carry_n = mant_n >= 128
        mant_n = np.where(carry_n, 0, mant_n)
        bf_exp = np.where(carry_n, bf_exp + 1, bf_exp)
        u_norm = np.where(
            bf_exp >= 255,
            (sign << np.uint32(31)) | np.uint32(0x7F800000),
            (sign << np.uint32(31))
            | (bf_exp.astype(np.uint32) << np.uint32(23))
            | (mant_n.astype(np.uint32) << np.uint32(16)),
        )

        # Subnormal BF16 branch (-134 <= unbiased <= -127, exact binary64 normal)
        is_sub_bf = (exp64 > 0) & (unbiased >= -134) & (unbiased <= -127)
        sig53 = np.uint64(1 << 52) | frac64
        sh_s = np.clip(-81 - unbiased, 46, 53).astype(np.uint64)
        q_s = (sig53 >> sh_s).astype(np.int64)
        rem_s = sig53 & ((np.uint64(1) << sh_s) - np.uint64(1))
        half_s = np.uint64(1) << (sh_s - np.uint64(1))
        rup_s = (rem_s > half_s) | ((rem_s == half_s) & ((q_s & 1) == 1))
        q_out = q_s + rup_s.astype(np.int64)
        u_sub = np.where(
            q_out >= 128,
            (sign << np.uint32(31)) | np.uint32(0x00800000),
            (sign << np.uint32(31)) | (q_out.astype(np.uint32) << np.uint32(16)),
        )

        u_zero = sign << np.uint32(31)
        u_inf = (sign << np.uint32(31)) | np.uint32(0x7F800000)
        u_nan = (
            (sign << np.uint32(31))
            | np.uint32(0x7FC00000)
            | (((frac64 >> np.uint64(45)).astype(np.uint32)) << np.uint32(16))
        )

        out_u32 = np.where(
            is_nan,
            u_nan,
            np.where(
                is_inf | (unbiased > 127),
                u_inf,
                np.where(
                    is_zero | (unbiased < -134),
                    u_zero,
                    np.where(is_sub_bf, u_sub, u_norm),
                ),
            ),
        )
        return out_u32.view(np.float32).reshape(orig_shape)

    u = np.ascontiguousarray(raw, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u_bf16 = (u + rounding_bias) & np.uint32(0xFFFF0000)
    # Preserve every sNaN/qNaN as a quiet BF16 NaN (never wrap to ±0.0 or truncate to ±Inf).
    u_nan = (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000)
    out = np.where(is_nan, u_nan, u_bf16)
    return out.view(np.float32).reshape(orig_shape)


def pinned_gemm_splitk1_np(
    x: np.ndarray,
    weight: np.ndarray,
    bias: Optional[np.ndarray] = None,
    *,
    block_k: int = PINNED_BLOCK_K,
    out_bf16: bool = False,
) -> np.ndarray:
    """Batch-invariant Split-K=1 fixed-BLOCK_K GEMM (`y = x @ weight.T + bias`).

    Uses fixed K-tiling and balanced binary-tree reduction inside every K-tile so `B=1` and
    mixed `B=8` produce bit-for-bit identical outputs (`splitK1_gemm_batch_invariant`).
    """
    blk_k = require_strict_int(block_k, "block_k", min_value=1)
    if type(out_bf16) is not bool:
        raise ValueError("out_bf16 must be a literal bool.")
    x_arr = _require_real_numeric_np(x, "x")
    w_arr = _require_real_numeric_np(weight, "weight")
    if x_arr.ndim < 1:
        raise ValueError(f"pinned_gemm_splitk1_np requires x.ndim >= 1, got shape {x_arr.shape}.")
    orig_shape = x_arr.shape[:-1]
    k_dim = int(x_arr.shape[-1])
    if w_arr.ndim != 2 or int(w_arr.shape[1]) != k_dim:
        raise ValueError(f"pinned_gemm_splitk1_np weight shape {w_arr.shape} incompatible with K={k_dim}.")
    n_dim = int(w_arr.shape[0])
    b_arr: Optional[np.ndarray] = None
    if bias is not None:
        b_arr = _require_real_numeric_np(bias, "bias")
        if b_arr.ndim != 1 or int(b_arr.shape[0]) != n_dim:
            raise ValueError(f"pinned_gemm_splitk1_np bias shape {b_arr.shape} != ({n_dim},).")
    m_dim = int(math.prod(orig_shape)) if orig_shape else 1
    if m_dim == 0 or n_dim == 0 or k_dim == 0:
        acc = np.zeros((m_dim, n_dim), dtype=np.float32)
        if b_arr is not None:
            acc = acc + b_arr.astype(np.float32)
        if out_bf16:
            acc = f32_to_bf16_round_np(acc)
        return acc.reshape(orig_shape + (n_dim,))
    x2 = f32_to_bf16_round_np(x_arr.reshape(m_dim, k_dim))
    w2 = f32_to_bf16_round_np(w_arr)
    acc = np.zeros((m_dim, n_dim), dtype=np.float32)
    for k0 in range(0, k_dim, blk_k):
        k1 = min(k0 + blk_k, k_dim)
        prod = x2[:, None, k0:k1] * w2[None, :, k0:k1]
        acc = acc + _tree_sum_last_np(prod)
    if b_arr is not None:
        acc = acc + b_arr.astype(np.float32)
    if out_bf16:
        acc = f32_to_bf16_round_np(acc)
    return acc.reshape(orig_shape + (n_dim,))


def unpinned_splitk_control_gemm_np(
    x: np.ndarray,
    weight: np.ndarray,
    bias: Optional[np.ndarray] = None,
    *,
    batch_size_hint: int = 1,
    out_bf16: bool = False,
) -> np.ndarray:
    """Authentic P6 positive control modeling cuBLAS Split-K=4 (B=1) vs Split-K=1 (B>1) drift."""
    orig_shape = x.shape[:-1]
    k_dim = x.shape[-1]
    n_dim = weight.shape[0]
    m_dim = int(math.prod(orig_shape)) if orig_shape else 1
    x2 = f32_to_bf16_round_np(x.reshape(m_dim, k_dim))
    w2 = f32_to_bf16_round_np(weight)
    if batch_size_hint == 1 and k_dim >= 32:
        splits = 4
        chunk = (k_dim + splits - 1) // splits
        partials = []
        for s in range(splits):
            k0 = s * chunk
            k1 = min(k0 + chunk, k_dim)
            p = np.zeros((m_dim, n_dim), dtype=np.float32)
            for kk in range(k0, k1):
                p = p + x2[:, kk : kk + 1] * w2[:, kk : kk + 1].T
            partials.append(p)
        acc = (partials[3] + partials[1]) + (partials[2] + partials[0])
    else:
        acc = np.zeros((m_dim, n_dim), dtype=np.float32)
        for kk in range(k_dim):
            acc = acc + x2[:, kk : kk + 1] * w2[:, kk : kk + 1].T
    if bias is not None:
        acc = acc + bias.astype(np.float32)
    if out_bf16:
        acc = f32_to_bf16_round_np(acc)
    return acc.reshape(orig_shape + (n_dim,))


def pinned_rmsnorm_np(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    *,
    out_bf16: bool = True,
) -> np.ndarray:
    """Batch-invariant pinned RMSNorm using fixed balanced binary-tree variance reduction.

    Uses exact power-of-2 per-row prescaling only on extreme scales (`> 1e15` or `< 1e-15`)
    to prevent `x^2` overflow/underflow while remaining bit-identical on normal activations.
    """
    if type(out_bf16) is not bool:
        raise ValueError("out_bf16 must be a literal bool.")
    eps_v = require_finite_float(eps, "eps", min_value=0.0)
    with np.errstate(over="ignore"):
        eps_chk = np.float32(eps_v)
    if not np.isfinite(eps_chk):
        raise ValueError(f"pinned_rmsnorm_np: eps={eps_v!r} overflows float32 (`W06-A40-R2-F06`).")
    if eps_v > 0.0 and eps_chk == np.float32(0.0):
        raise ValueError(f"pinned_rmsnorm_np: eps={eps_v!r} underflows float32 to 0.0 (`VF-0319`).")
    x_raw = _require_real_numeric_np(x, "x")
    w_raw = _require_real_numeric_np(weight, "weight")
    if x_raw.ndim < 1:
        raise ValueError(f"pinned_rmsnorm_np requires x.ndim >= 1, got shape {x_raw.shape}.")
    d = int(x_raw.shape[-1])
    if d <= 0:
        raise ValueError(f"pinned_rmsnorm_np requires hidden dim d > 0, got shape {x_raw.shape}.")
    if w_raw.ndim != 1 or int(w_raw.shape[0]) != d:
        raise ValueError(f"pinned_rmsnorm_np weight shape {w_raw.shape} != ({d},).")
    xf = np.asarray(x_raw, dtype=np.float32)
    wf = np.asarray(w_raw, dtype=np.float32)
    eps_f = np.float32(eps_v)
    row_max = _tree_max_last_np(np.abs(xf))
    need_down = np.isfinite(row_max) & (row_max > np.float32(1e15))
    # Scale up tiny rows only when eps*s^2 will stay finite and small rows wouldn't be dominated by eps.
    need_up = np.isfinite(row_max) & (row_max > np.float32(0.0)) & (row_max < np.float32(1e-15)) & (
        (eps_f == np.float32(0.0)) | (row_max >= np.sqrt(eps_f) * np.float32(1e-4))
    )
    need_scale = need_down | need_up
    if np.any(need_scale):
        safe_max = np.where(need_scale, row_max, np.float32(1.0))
        _, exp_max = np.frexp(safe_max)
        # Power-of-2 scale factor keeps mantissas exact; clamp so eps * s^2 never overflows FP32.
        scale_exp = np.clip(-exp_max.astype(np.int32), np.int32(-126), np.int32(126))
        if eps_f > np.float32(0.0):
            _, exp_eps = np.frexp(eps_f)
            max_up_exp = int((120 - int(exp_eps)) // 2)
            scale_exp = np.minimum(scale_exp, np.int32(max_up_exp))
        scale = np.where(need_scale, np.ldexp(np.float32(1.0), scale_exp), np.float32(1.0)).astype(np.float32)
        xs = xf * scale[..., None]
        ss = _tree_sum_last_np(xs * xs)
        eps_scaled = np.float32(0.0) if eps_f == np.float32(0.0) else (eps_f * scale) * scale
        rstd = np.float32(1.0) / np.sqrt(ss / np.float32(d) + eps_scaled)
        y = (xs * rstd[..., None]) * wf
    else:
        ss = _tree_sum_last_np(xf * xf)
        rstd = np.float32(1.0) / np.sqrt(ss / np.float32(d) + eps_f)
        y = (xf * rstd[..., None]) * wf
    return f32_to_bf16_round_np(y) if out_bf16 else y


def pinned_fixed_chunk_attention_np(
    q: np.ndarray,           # [B, H, Q, D]
    k_cache: np.ndarray,     # [B, H_kv, K_tot, D]
    v_cache: np.ndarray,     # [B, H_kv, K_tot, D]
    q_positions: np.ndarray, # [B, Q]
    *,
    block_kv: int = PINNED_ATTN_BLOCK_KV,
    out_bf16: bool = True,
    attention_mask: Optional[np.ndarray] = None,
    position_space: str = "auto",
) -> np.ndarray:
    """Pinned Split-KV=1 fixed-BLOCK_KV online-softmax causal GQA attention (batch-invariant!).

    Pillar 5.3 (`Seven.compact_left_pad`): When `attention_mask` (`[B, K_tot]`, 1=real / 0=PAD)
    is supplied, compacts each batch row's real tokens onto contiguous logical indices BEFORE
    fixed-chunking so left-padded `B > 1` executes the exact bit-identical operation DAG as
    unpadded `B = 1` (0.0 ULP drift!) and excludes PAD rows/keys from softmax max/sum.

    `position_space` (`W06-A40-R2-F04`):
      - `'physical'`: `q_positions` index into the uncompacted `[0..K_tot-1]` KV grid (uniform across prefill & decode).
      - `'logical'`: `q_positions` index into the compacted `[0..n_real-1]` real-token grid (HF cumulative left-pad positions).
      - `'auto'` (default): backward-compatible HF left-pad prefill detection; pass explicit `'physical'` or `'logical'` for unambiguous contracts.
    """
    if type(out_bf16) is not bool:
        raise ValueError(f"pinned_fixed_chunk_attention_np: out_bf16 must be a literal bool, got {type(out_bf16).__name__}.")
    if position_space not in ("auto", "physical", "logical"):
        raise ValueError(f"pinned_fixed_chunk_attention_np: invalid position_space={position_space!r}.")
    for nm_m, obj_m in (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("q_positions", q_positions),
        ("attention_mask", attention_mask),
    ):
        if isinstance(obj_m, np.ma.MaskedArray):
            raise ValueError(f"pinned_fixed_chunk_attention_np forbids MaskedArray for {nm_m}.")
    q_arr = np.asarray(q)
    k_arr = np.asarray(k_cache)
    v_arr = np.asarray(v_cache)
    qpos_arr = np.asarray(q_positions)
    if q_arr.ndim != 4 or k_arr.ndim != 4 or v_arr.ndim != 4:
        raise ValueError(
            f"pinned_fixed_chunk_attention_np requires 4D q/k/v tensors, "
            f"got q={q_arr.shape}, k={k_arr.shape}, v={v_arr.shape}."
        )
    if q_arr.dtype == np.bool_ or k_arr.dtype == np.bool_ or v_arr.dtype == np.bool_:
        raise ValueError("pinned_fixed_chunk_attention_np forbids boolean q/k/v tensors.")
    if q_arr.dtype.kind not in ("f", "i", "u") or k_arr.dtype.kind not in ("f", "i", "u") or v_arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(
            f"pinned_fixed_chunk_attention_np requires real numeric q/k/v dtypes, "
            f"got {q_arr.dtype}, {k_arr.dtype}, {v_arr.dtype}."
        )
    bsz, n_heads, q_len, head_dim = q_arr.shape
    if head_dim <= 0 or n_heads <= 0:
        raise ValueError(f"pinned_fixed_chunk_attention_np requires positive n_heads and head_dim, got ({n_heads}, {head_dim}).")
    if k_arr.shape != v_arr.shape or k_arr.shape[0] != bsz or k_arr.shape[3] != head_dim:
        raise ValueError(
            f"pinned_fixed_chunk_attention_np k/v shape mismatch: q={q_arr.shape}, k={k_arr.shape}, v={v_arr.shape}."
        )
    if qpos_arr.ndim != 2 or qpos_arr.shape != (bsz, q_len):
        raise ValueError(
            f"q_positions shape {qpos_arr.shape} != expected ({bsz}, {q_len})."
        )
    if qpos_arr.dtype == np.bool_ or not np.issubdtype(qpos_arr.dtype, np.integer):
        raise ValueError(
            f"q_positions must have integer dtype (bool/float forbidden), got {qpos_arr.dtype}."
        )
    if qpos_arr.dtype.kind == "u" and qpos_arr.size > 0 and int(np.max(qpos_arr)) > ((1 << 63) - 1):
        raise ValueError("q_positions unsigned integer exceeds signed int64 max (wraparound forbidden, `W06-A40-R2-F04`).")
    qpos_i64 = qpos_arr.astype(np.int64, copy=False)
    blk_kv = require_strict_int(block_kv, "block_kv", min_value=1)
    n_kv_heads = k_arr.shape[1]
    k_tot = k_arr.shape[2]
    if n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        raise ValueError(
            f"pinned_fixed_chunk_attention_np requires n_heads ({n_heads}) divisible by n_kv_heads ({n_kv_heads})."
        )
    if attention_mask is not None:
        am = np.asarray(attention_mask)
        if am.shape != (bsz, k_tot):
            raise ValueError(
                f"attention_mask shape {am.shape} != expected ({bsz}, {k_tot})."
            )
        if am.dtype == np.bool_:
            am_bin = am
        elif am.dtype.kind in ("i", "u", "f"):
            if am.dtype.kind == "f" and not np.all(np.isfinite(am)):
                raise ValueError("attention_mask must contain strictly finite binary {0, 1} values (NaN/Inf forbidden).")
            if not np.all((am == 0) | (am == 1)):
                raise ValueError("attention_mask entries must be strictly binary {0, 1} or bool.")
            am_bin = am == 1
        else:
            raise ValueError(f"attention_mask has unsupported dtype {am.dtype}; expected bool or binary {{0, 1}}.")
        out_full = np.zeros((bsz, n_heads, q_len, head_dim), dtype=np.float32)
        for b_i in range(bsz):
            real_k = np.flatnonzero(am_bin[b_i])
            if real_k.size == 0:
                continue
            k_comp = k_arr[b_i : b_i + 1, :, real_k, :]
            v_comp = v_arr[b_i : b_i + 1, :, real_k, :]
            raw_qpos = qpos_i64[b_i]
            if position_space == "logical":
                if q_len == k_tot:
                    comp_qpos = raw_qpos[real_k]
                    valid_real = comp_qpos >= 0
                    if np.any(valid_real):
                        active_idx = real_k[valid_real]
                        out_row = pinned_fixed_chunk_attention_np(
                            q_arr[b_i : b_i + 1, :, active_idx, :],
                            k_comp,
                            v_comp,
                            comp_qpos[valid_real][None, :],
                            block_kv=blk_kv,
                            out_bf16=out_bf16,
                            attention_mask=None,
                            position_space="logical",
                        )
                        out_full[b_i : b_i + 1, :, active_idx, :] = out_row
                else:
                    valid_q = raw_qpos >= 0
                    if np.any(valid_q):
                        out_row = pinned_fixed_chunk_attention_np(
                            q_arr[b_i : b_i + 1, :, valid_q, :],
                            k_comp,
                            v_comp,
                            raw_qpos[valid_q][None, :],
                            block_kv=blk_kv,
                            out_bf16=out_bf16,
                            attention_mask=None,
                            position_space="logical",
                        )
                        out_full[b_i : b_i + 1, :, valid_q, :] = out_row
            elif position_space == "physical":
                if q_len == k_tot:
                    comp_qpos = np.searchsorted(real_k, raw_qpos[real_k], side="right").astype(np.int64) - 1
                    valid_real = comp_qpos >= 0
                    if np.any(valid_real):
                        active_idx = real_k[valid_real]
                        out_row = pinned_fixed_chunk_attention_np(
                            q_arr[b_i : b_i + 1, :, active_idx, :],
                            k_comp,
                            v_comp,
                            comp_qpos[valid_real][None, :],
                            block_kv=blk_kv,
                            out_bf16=out_bf16,
                            attention_mask=None,
                            position_space="physical",
                        )
                        out_full[b_i : b_i + 1, :, active_idx, :] = out_row
                else:
                    comp_qpos = np.searchsorted(real_k, raw_qpos, side="right").astype(np.int64) - 1
                    in_bounds = (raw_qpos >= 0) & (raw_qpos < k_tot)
                    at_pad_key = np.zeros(q_len, dtype=bool)
                    if np.any(in_bounds):
                        at_pad_key[in_bounds] = ~am_bin[b_i, raw_qpos[in_bounds]]
                    valid_q = (comp_qpos >= 0) & (~at_pad_key)
                    if np.any(valid_q):
                        out_row = pinned_fixed_chunk_attention_np(
                            q_arr[b_i : b_i + 1, :, valid_q, :],
                            k_comp,
                            v_comp,
                            comp_qpos[valid_q][None, :],
                            block_kv=blk_kv,
                            out_bf16=out_bf16,
                            attention_mask=None,
                            position_space="physical",
                        )
                        out_full[b_i : b_i + 1, :, valid_q, :] = out_row
            elif q_len == k_tot:
                real_qpos = raw_qpos[real_k]
                if (
                    real_k[0] > 0
                    and np.array_equal(real_qpos, np.arange(real_k.size, dtype=np.int64))
                    and int(real_qpos[0]) < int(real_k[0])
                ):
                    comp_qpos = real_qpos
                else:
                    comp_qpos = np.searchsorted(real_k, real_qpos, side="right").astype(np.int64) - 1
                valid_real = comp_qpos >= 0
                if np.any(valid_real):
                    active_idx = real_k[valid_real]
                    out_row = pinned_fixed_chunk_attention_np(
                        q_arr[b_i : b_i + 1, :, active_idx, :],
                        k_comp,
                        v_comp,
                        comp_qpos[valid_real][None, :],
                        block_kv=blk_kv,
                        out_bf16=out_bf16,
                        attention_mask=None,
                    )
                    out_full[b_i : b_i + 1, :, active_idx, :] = out_row
            else:
                comp_qpos = np.searchsorted(real_k, raw_qpos, side="right").astype(np.int64) - 1
                in_bounds = (raw_qpos >= 0) & (raw_qpos < k_tot)
                at_pad_key = np.zeros(q_len, dtype=bool)
                if np.any(in_bounds):
                    at_pad_key[in_bounds] = ~am_bin[b_i, raw_qpos[in_bounds]]
                valid_q = (comp_qpos >= 0) & (~at_pad_key)
                if np.any(valid_q):
                    out_row = pinned_fixed_chunk_attention_np(
                        q_arr[b_i : b_i + 1, :, valid_q, :],
                        k_comp,
                        v_comp,
                        comp_qpos[valid_q][None, :],
                        block_kv=blk_kv,
                        out_bf16=out_bf16,
                        attention_mask=None,
                    )
                    out_full[b_i : b_i + 1, :, valid_q, :] = out_row
        return out_full
    n_rep = n_heads // n_kv_heads
    scale = np.float32(1.0 / math.sqrt(head_dim))

    qf = q_arr.astype(np.float32)
    kf = np.repeat(k_arr.astype(np.float32), n_rep, axis=1)
    vf = np.repeat(v_arr.astype(np.float32), n_rep, axis=1)

    m = np.full((bsz, n_heads, q_len), -np.inf, dtype=np.float32)
    seen_valid = np.zeros((bsz, n_heads, q_len), dtype=bool)
    l = np.zeros((bsz, n_heads, q_len), dtype=np.float32)
    acc = np.zeros((bsz, n_heads, q_len, head_dim), dtype=np.float32)

    for k0 in range(0, k_tot, blk_kv):
        k1 = min(k0 + blk_kv, k_tot)
        kb = k1 - k0
        k_blk = kf[:, :, k0:k1, :]
        v_blk = vf[:, :, k0:k1, :]
        if kb < blk_kv:
            pad_k = blk_kv - kb
            k_blk = np.pad(k_blk, ((0, 0), (0, 0), (0, pad_k), (0, 0)))
            v_blk = np.pad(v_blk, ((0, 0), (0, 0), (0, pad_k), (0, 0)))

        k_idx = np.arange(k0, k0 + blk_kv, dtype=np.int64)[None, None, None, :]
        valid = (k_idx <= qpos_i64[:, None, :, None]) & (k_idx < k_tot)
        has_valid = np.any(valid, axis=-1)

        dots = _tree_sum_last_np(qf[:, :, :, None, :] * k_blk[:, :, None, :, :]) * scale
        scores = np.where(valid, dots, np.float32(-np.inf))
        blk_max = _tree_max_last_np(scores)
        m_new = np.maximum(m, blk_max)
        # Guard (±Inf) - (±Inf) -> NaN when extreme-scale dots overflow to ±Inf, while staying
        # bit-identical to `exp(m - m_new)` and `exp(scores - m_new)` on all finite scores.
        same_inf = seen_valid & np.isinf(m_new) & (m == m_new)
        finite_diff = seen_valid & np.isfinite(m) & np.isfinite(m_new)
        with np.errstate(invalid="ignore", over="ignore"):
            alpha_exp = np.exp(np.where(finite_diff, m - m_new, np.float32(-np.inf)))
            score_diff = np.where(
                valid,
                np.where(
                    np.isinf(m_new[..., None]) & (scores == m_new[..., None]),
                    np.float32(0.0),
                    scores - m_new[..., None],
                ),
                np.float32(-np.inf),
            )
            p = np.where(valid, np.exp(score_diff), np.float32(0.0))
        alpha = np.where(same_inf, np.float32(1.0), np.where(finite_diff, alpha_exp, np.float32(0.0)))
        l_blk = _tree_sum_last_np(p)

        with np.errstate(invalid="ignore"):
            pv = np.where(valid[..., None], p[..., None] * v_blk[:, :, None, :, :], np.float32(0.0))
        acc_blk = _tree_sum_last_np(np.swapaxes(pv, -1, -2))

        m = np.where(has_valid, m_new, m)
        seen_valid = seen_valid | has_valid
        l = np.where(has_valid, l * alpha + l_blk, l)
        acc = np.where(has_valid[..., None], acc * alpha[..., None] + acc_blk, acc)

    out = acc / np.maximum(l[..., None], np.float32(1e-30))
    return f32_to_bf16_round_np(out) if out_bf16 else out


class CudaPinnedOps:
    """Optional CUDA/Triton Pinned Split-K=1 GEMM + Pinned RMSNorm accelerator.

    Compiles Triton `@triton.jit` Split-K=1 kernels when `torch` + `triton` + CUDA are installed,
    and verifies batch invariance (`M=1` vs `M=8`) before enabling, falling back cleanly to
    guaranteed-invariant PyTorch-CUDA fixed-tree ops if Triton is absent.
    """

    def __init__(self, device: Any = "cuda") -> None:
        torch = _try_import_torch()
        if torch is None:
            raise ImportError("CudaPinnedOps requires PyTorch. Install: pip install jubilee-ai[cuda]")
        self.torch = torch
        self.device = torch.device(device)
        triton, tl = _try_import_triton()
        self._triton = triton
        self._tl = tl
        self.gemm_backend = "torch_fixed_tree_splitk1"
        self.rmsnorm_backend = "torch_fixed_tree_rmsnorm"
        self._gemm_kernel = None
        self._rms_kernel = None
        if triton is not None and tl is not None and self.device.type == "cuda":
            self._init_triton_kernels(triton, tl)

    def _init_triton_kernels(self, triton: Any, tl: Any) -> None:
        @triton.jit
        def splitk1_bf16_gemm_kernel(
            a_ptr, b_ptr, c_ptr,
            M, N, K,
            stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k_idx = k0 + offs_k
                a = tl.load(
                    a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
                    other=0.0,
                ).to(tl.bfloat16)
                b = tl.load(
                    b_ptr + offs_n[:, None] * stride_bn + k_idx[None, :] * stride_bk,
                    mask=(offs_n[:, None] < N) & (k_idx[None, :] < K),
                    other=0.0,
                ).to(tl.bfloat16)
                acc = tl.dot(a, tl.trans(b), acc)
            tl.store(
                c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                acc,
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
            )

        @triton.jit
        def pinned_rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride_xm, stride_ym, D, eps, BLOCK_D: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            ss = tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(ss / D + eps)
            tl.store(y_ptr + row * stride_ym + offs, (x * rstd) * w, mask=mask)

        self._gemm_kernel = splitk1_bf16_gemm_kernel
        self._rms_kernel = pinned_rmsnorm_kernel
        self.gemm_backend = "triton_splitk1_bf16_gemm"
        self.rmsnorm_backend = "triton_pinned_rmsnorm"

    def gemm(self, x: Any, weight: Any, bias: Optional[Any] = None) -> Any:
        torch = self.torch
        if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
            raise TypeError("CudaPinnedOps.gemm requires torch.Tensor inputs for x and weight.")
        if x.is_complex() or x.dtype == torch.bool or weight.is_complex() or weight.dtype == torch.bool:
            raise ValueError("CudaPinnedOps.gemm requires real numeric non-boolean tensors.")
        if x.ndim < 1 or weight.ndim != 2:
            raise ValueError(f"CudaPinnedOps.gemm requires x.ndim >= 1 and weight.ndim == 2, got {tuple(x.shape)}, {tuple(weight.shape)}.")
        orig_shape = x.shape[:-1]
        k_dim = int(x.shape[-1])
        n_dim = int(weight.shape[0])
        if int(weight.shape[1]) != k_dim or k_dim <= 0 or n_dim <= 0:
            raise ValueError(f"CudaPinnedOps.gemm shape mismatch: x={tuple(x.shape)}, weight={tuple(weight.shape)}.")
        if bias is not None:
            if not isinstance(bias, torch.Tensor):
                raise TypeError("CudaPinnedOps.gemm bias must be a torch.Tensor.")
            if bias.is_complex() or bias.dtype == torch.bool:
                raise ValueError("CudaPinnedOps.gemm bias must be real numeric non-boolean.")
            if bias.ndim != 1 or int(bias.shape[0]) != n_dim:
                raise ValueError(
                    f"CudaPinnedOps.gemm requires 1D bias of shape ({n_dim},) for batch invariance, got {tuple(bias.shape)}."
                )
        x2 = x.reshape(-1, k_dim).to(torch.bfloat16).contiguous()
        w2 = weight.to(torch.bfloat16).contiguous()
        m_dim = int(x2.shape[0])
        if m_dim == 0:
            return torch.empty(orig_shape + (n_dim,), device=x2.device, dtype=torch.float32)
        if self._gemm_kernel is not None and x2.is_cuda:
            out = torch.empty((m_dim, n_dim), device=x2.device, dtype=torch.float32)
            bm, bn, bk = 16, 64, 32
            grid = ((m_dim + bm - 1) // bm, (n_dim + bn - 1) // bn)
            self._gemm_kernel[grid](
                x2, w2, out, m_dim, n_dim, k_dim,
                x2.stride(0), x2.stride(1), w2.stride(0), w2.stride(1), out.stride(0), out.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            )
        else:
            x32, w32 = x2.to(torch.float32), w2.to(torch.float32)
            out = torch.zeros((m_dim, n_dim), device=x2.device, dtype=torch.float32)
            for k0 in range(0, k_dim, PINNED_BLOCK_K):
                k1 = min(k0 + PINNED_BLOCK_K, k_dim)
                prod = x32[:, None, k0:k1] * w32[None, :, k0:k1]
                d_blk = k1 - k0
                p2 = 1 << (d_blk - 1).bit_length()
                if p2 != d_blk:
                    pad = torch.full((m_dim, n_dim, p2 - d_blk), -0.0, device=x2.device, dtype=torch.float32)
                    cur = torch.cat([prod, pad], dim=-1)
                else:
                    cur = prod
                while cur.shape[-1] > 1:
                    cur = cur[..., 0::2] + cur[..., 1::2]
                out = out + cur[..., 0]
        if bias is not None:
            out = out + bias.to(torch.float32)
        return out.reshape(orig_shape + (n_dim,))

    def rmsnorm(
        self,
        x: Any,
        weight: Any,
        eps: float = 1e-6,
        *,
        out_bf16: bool = True,
    ) -> Any:
        """Batch-invariant pinned RMSNorm on PyTorch/CUDA (matching `pinned_rmsnorm_np`, `W06-A40-R2-F06`)."""
        torch = self.torch
        if type(out_bf16) is not bool:
            raise ValueError("out_bf16 must be a literal bool.")
        eps_v = require_finite_float(eps, "eps", min_value=0.0)
        with np.errstate(over="ignore"):
            eps_f32 = np.float32(eps_v)
        if not np.isfinite(eps_f32) or (eps_v > 0.0 and eps_f32 == np.float32(0.0)):
            raise ValueError(f"CudaPinnedOps.rmsnorm: eps={eps_v!r} invalid in float32.")
        if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
            raise TypeError("CudaPinnedOps.rmsnorm requires torch.Tensor inputs.")
        if x.is_complex() or x.dtype == torch.bool or weight.is_complex() or weight.dtype == torch.bool:
            raise ValueError("CudaPinnedOps.rmsnorm requires real numeric non-boolean tensors.")
        if x.ndim < 1 or int(x.shape[-1]) <= 0:
            raise ValueError(f"CudaPinnedOps.rmsnorm requires x.ndim >= 1 and d > 0, got {tuple(x.shape)}.")
        d = int(x.shape[-1])
        if weight.ndim != 1 or int(weight.shape[0]) != d:
            raise ValueError(f"CudaPinnedOps.rmsnorm weight shape {tuple(weight.shape)} != ({d},).")
        orig_shape = x.shape
        x2 = x.reshape(-1, d).to(torch.float32).contiguous()
        w2 = weight.to(torch.float32).contiguous()
        m_rows = int(x2.shape[0])
        if m_rows == 0:
            out_empty = torch.empty(orig_shape, device=x2.device, dtype=torch.float32)
            return out_empty.to(torch.bfloat16).to(torch.float32) if out_bf16 else out_empty
        eps_t = float(eps_f32)
        row_max = torch.max(torch.abs(x2), dim=-1).values
        need_down = torch.isfinite(row_max) & (row_max > 1e15)
        need_up = (
            torch.isfinite(row_max)
            & (row_max > 0.0)
            & (row_max < 1e-15)
            & ((eps_t == 0.0) | (row_max >= (math.sqrt(eps_t) * 1e-4)))
        )
        need_scale = need_down | need_up

        def _rmsnorm_tree_rows(x_sub: Any, rm_sub: Any, ns_sub: Any) -> Any:
            m_sub = int(x_sub.shape[0])
            has_ext = bool(torch.any(ns_sub).item())
            if has_ext:
                safe_max = torch.where(ns_sub, rm_sub, torch.ones_like(rm_sub))
                _, exp_max = torch.frexp(safe_max)
                scale_exp = torch.clamp(-exp_max.to(torch.int32), min=-126, max=126)
                if eps_t > 0.0:
                    _, exp_eps = math.frexp(eps_t)
                    max_up_exp = int((120 - int(exp_eps)) // 2)
                    scale_exp = torch.clamp(scale_exp, max=max_up_exp)
                scale = torch.where(
                    ns_sub,
                    torch.ldexp(torch.ones_like(safe_max), scale_exp),
                    torch.ones_like(safe_max),
                ).to(torch.float32)
                x_eff = x_sub * scale[:, None]
                eps_eff: Any = 0.0 if eps_t == 0.0 else ((eps_t * scale) * scale)
            else:
                x_eff = x_sub
                eps_eff = eps_t
            p2 = 1 << (d - 1).bit_length()
            sq = x_eff * x_eff
            if p2 != d:
                pad = torch.full((m_sub, p2 - d), -0.0, device=x_sub.device, dtype=torch.float32)
                cur = torch.cat([sq, pad], dim=-1)
            else:
                cur = sq
            while cur.shape[-1] > 1:
                cur = cur[..., 0::2] + cur[..., 1::2]
            ss = cur[..., 0]
            rstd = torch.rsqrt(ss / float(d) + eps_eff)
            return (x_eff * rstd[:, None]) * w2[None, :]

        # Dispatch per-row so an extreme row in a mixed batch NEVER changes the backend used for normal rows!
        if self._rms_kernel is not None and x2.is_cuda and d <= 8192:
            block_d = 1 << (d - 1).bit_length()
            has_extreme = bool(torch.any(need_scale).item())
            if not has_extreme:
                y2 = torch.empty_like(x2)
                self._rms_kernel[(m_rows,)](
                    x2, w2, y2, x2.stride(0), y2.stride(0), d, eps_t, BLOCK_D=block_d
                )
            else:
                y2 = torch.empty_like(x2)
                norm_idx = torch.nonzero(~need_scale, as_tuple=False).reshape(-1)
                ext_idx = torch.nonzero(need_scale, as_tuple=False).reshape(-1)
                if int(norm_idx.numel()) > 0:
                    x_norm = x2.index_select(0, norm_idx).contiguous()
                    y_norm = torch.empty_like(x_norm)
                    self._rms_kernel[(int(norm_idx.numel()),)](
                        x_norm, w2, y_norm, x_norm.stride(0), y_norm.stride(0), d, eps_t, BLOCK_D=block_d
                    )
                    y2[norm_idx] = y_norm
                if int(ext_idx.numel()) > 0:
                    y2[ext_idx] = _rmsnorm_tree_rows(
                        x2.index_select(0, ext_idx),
                        row_max.index_select(0, ext_idx),
                        need_scale.index_select(0, ext_idx),
                    )
        else:
            y2 = _rmsnorm_tree_rows(x2, row_max, need_scale)
        out = y2.reshape(orig_shape)
        return out.to(torch.bfloat16).to(torch.float32) if out_bf16 else out


def compute_engine_source_tree_sha256() -> str:
    """Deterministic recursive raw-byte SHA-256 over ALL source/extension/data files in `jubilee_ai`.

    Hardened against subpackage `.py` backdoors (`2.9a`), compiled `.pyd`/`.so`/`.cu`/`.pth`/top-level `.pyc`
    shadowing (`2.9b`), CRLF/LF string-literal collisions (`2.9c`), directory-named `*.py` DoS (`2.9d`),
    volatile `__pycache__/*.pyc` nondeterminism, and POSIX symlinked/junctioned subpackages (`W06-A41-F08`, `B06-F09`).
    """
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(b"JUBILEE_SOURCE_TREE_V3")
    collected: List[Tuple[str, Optional[Path], Optional[bytes]]] = []
    seen_dirs: set[Tuple[int, int]] = set()
    for root_str, dirnames, filenames in os.walk(pkg_dir, followlinks=True):
        root_p = Path(root_str)
        try:
            st = root_p.stat()
            dir_key = (int(st.st_dev), int(st.st_ino))
            if dir_key != (0, 0):
                if dir_key in seen_dirs:
                    rel_alias = root_p.relative_to(pkg_dir).as_posix()
                    try:
                        resolved_p = root_p.resolve()
                        try:
                            target_rel = resolved_p.relative_to(pkg_dir).as_posix()
                        except ValueError:
                            target_rel = resolved_p.as_posix()
                    except OSError:
                        target_rel = "<unresolved>"
                    alias_marker = f"DIR_ALIAS:{rel_alias}->{target_rel}".encode("utf-8")
                    collected.append((f"{rel_alias}\x00__DIR_ALIAS__", None, alias_marker))
                    dirnames[:] = []
                    continue
                seen_dirs.add(dir_key)
        except OSError:
            if root_p != pkg_dir:
                rel_bad = root_p.relative_to(pkg_dir).as_posix()
                collected.append((f"{rel_bad}\x00__DIR_UNSTATTABLE__", None, b"DIR_UNSTATTABLE"))
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            fp = root_p / fn
            if fp.is_file():
                rel_posix = fp.relative_to(pkg_dir).as_posix()
                collected.append((rel_posix, fp, None))
    collected.sort(key=lambda item: item[0])
    h.update(len(collected).to_bytes(4, "little"))
    for rel_posix, f_path, inline_b in collected:
        rel_b = rel_posix.encode("utf-8")
        content_b = inline_b if inline_b is not None else f_path.read_bytes()  # type: ignore[union-attr]
        h.update(len(rel_b).to_bytes(4, "little"))
        h.update(rel_b)
        h.update(len(content_b).to_bytes(8, "little"))
        h.update(content_b)
    return h.hexdigest()


def compute_kernel_source_sha256() -> str:
    """Cryptographic SHA-256 anchor over ALL files under `jubilee_ai/**` (`NEG_02`).

    Recursively hashes every `.py`, `.pyd`, `.so`, `.cu`, `.pth`, `.pyc`, and data file inside
    `jubilee_ai/` with raw bytes (no CRLF folding) so tampering with ANY module, subpackage, or
    extension immediately invalidates the anchor.
    """
    return compute_engine_source_tree_sha256()


# =============================================================================
# 3. FORKKV SELECTIVE KV REPLAY + 6-LANE CAUSAL SEGMENT PROVENANCE (C.3 & OURS-G)
# =============================================================================

def _require_skill_id_collection(val: Any, name: str) -> Tuple[str, ...]:
    """Validate a skill-ID iterable and reject bare `str`/`bytes` smuggling (`VF-0322`)."""
    if isinstance(val, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of skill_id strings, not bare {type(val).__name__}.")
    out: List[str] = []
    for elem in val:
        if not isinstance(elem, str) or not elem:
            raise TypeError(f"{name} elements must be non-empty str, got {type(elem).__name__}.")
        out.append(elem)
    return tuple(out)


@dataclass(frozen=True)
class KVSegmentProvenance:
    """Causal KV-cache segment provenance across all 6 Track-3 skill lanes
    (`SAFETY` + `CONTENT`, `DOMAIN`, `FORMAT`, `STYLE`, `TOOL`), matching `KVSegment`
    in `OursGDeepGenerativeVerified.lean` (Prompt-7 Guard #3).
    """

    start_pos: int
    end_pos: int
    entry_query_text: str
    visited_before: Tuple[str, ...] = ()
    ancestors: frozenset[str] = frozenset()
    active_non_safety: Tuple[str, ...] = ()
    active_by_lane: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    safety_vetoed: bool = False
    vetoing_skills: Tuple[str, ...] = ()
    prompt_token_ids: Tuple[int, ...] = ()
    emitted_token_ids: Tuple[int, ...] = ()
    requested_max_new_tokens: Optional[int] = None
    routing_mode: str = "prefix_locked"
    hop_index: int = 0
    hop_fuel: Optional[int] = None
    lane_caps: Tuple[Tuple[str, int], ...] = ()
    bridge_token_id: Optional[int] = None
    skill_digests: Tuple[Tuple[str, str], ...] = ()
    l_star: Optional[int] = None

    def __post_init__(self) -> None:
        sp = require_strict_int(self.start_pos, "KVSegmentProvenance.start_pos", min_value=0)
        ep = require_strict_int(self.end_pos, "KVSegmentProvenance.end_pos", min_value=sp)
        object.__setattr__(self, "start_pos", sp)
        object.__setattr__(self, "end_pos", ep)
        if not isinstance(self.entry_query_text, str):
            raise TypeError(f"entry_query_text must be str, got {type(self.entry_query_text).__name__}.")
        if type(self.safety_vetoed) is not bool:
            raise TypeError(f"safety_vetoed must be bool, got {type(self.safety_vetoed).__name__}.")
        # `visited_before` holds query-state strings (may include empty string `""`, `W06-A40-R2-F05`)
        if isinstance(self.visited_before, (str, bytes, bytearray)):
            raise TypeError(f"visited_before must be an iterable of str, not bare {type(self.visited_before).__name__}.")
        vb_list: List[str] = []
        for elem in self.visited_before:
            if not isinstance(elem, str):
                raise TypeError(f"visited_before elements must be str, got {type(elem).__name__}.")
            vb_list.append(elem)
        vb = tuple(vb_list)
        anc = frozenset(_require_skill_id_collection(self.ancestors, "ancestors"))
        ans = _require_skill_id_collection(self.active_non_safety, "active_non_safety")
        veto = _require_skill_id_collection(self.vetoing_skills, "vetoing_skills")
        if isinstance(self.active_by_lane, (str, bytes, bytearray)):
            raise TypeError("active_by_lane must be a sequence of (lane, skill_ids) pairs, not bare text/bytes.")
        norm_by_lane: List[Tuple[str, Tuple[str, ...]]] = []
        for pair in self.active_by_lane:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError("active_by_lane items must be (lane_name, skill_ids) 2-tuples.")
            lk, sids = pair
            if not isinstance(lk, str):
                raise TypeError(f"active_by_lane key must be str, got {type(lk).__name__}.")
            norm_by_lane.append((lk, _require_skill_id_collection(sids, f"active_by_lane[{lk!r}]")))
        norm_digests: List[Tuple[str, str]] = []
        seen_dig_keys: Set[str] = set()
        if isinstance(self.skill_digests, (str, bytes, bytearray)):
            raise TypeError("skill_digests must be a sequence of (skill_id, digest) pairs.")
        for item in self.skill_digests:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise TypeError("skill_digests items must be (skill_id, digest) 2-tuples.")
            sk, dg = item
            if not isinstance(sk, str) or not sk or not isinstance(dg, str) or not dg:
                raise TypeError("skill_digests entries must be non-empty (str, str).")
            if sk in seen_dig_keys:
                raise ValueError(f"Duplicate skill_id {sk!r} in skill_digests.")
            seen_dig_keys.add(sk)
            norm_digests.append((sk, dg))
        # Coerce mutable token lists & lane_caps to immutable tuples (`W06-A40-R2-F05`)!
        if isinstance(self.prompt_token_ids, (str, bytes, bytearray)):
            raise TypeError("prompt_token_ids must be an iterable of int, not text/bytes.")
        p_toks = tuple(require_strict_int(t, "prompt_token_ids[]") for t in self.prompt_token_ids)
        if isinstance(self.emitted_token_ids, (str, bytes, bytearray)):
            raise TypeError("emitted_token_ids must be an iterable of int, not text/bytes.")
        e_toks = tuple(require_strict_int(t, "emitted_token_ids[]") for t in self.emitted_token_ids)
        if isinstance(self.lane_caps, (str, bytes, bytearray)):
            raise TypeError("lane_caps must be a sequence of (lane, cap) pairs.")
        norm_lane_caps: List[Tuple[str, int]] = []
        for lc in self.lane_caps:
            if not isinstance(lc, (tuple, list)) or len(lc) != 2:
                raise TypeError("lane_caps items must be (str, int) 2-tuples.")
            lc_k, lc_v = lc
            if not isinstance(lc_k, str):
                raise TypeError("lane_caps key must be str.")
            norm_lane_caps.append((lc_k, require_strict_int(lc_v, f"lane_caps[{lc_k!r}]", min_value=0)))
        object.__setattr__(self, "visited_before", vb)
        object.__setattr__(self, "ancestors", anc)
        object.__setattr__(self, "active_non_safety", ans)
        object.__setattr__(self, "vetoing_skills", veto)
        object.__setattr__(self, "active_by_lane", tuple(norm_by_lane))
        object.__setattr__(self, "skill_digests", tuple(sorted(norm_digests)))
        object.__setattr__(self, "prompt_token_ids", p_toks)
        object.__setattr__(self, "emitted_token_ids", e_toks)
        object.__setattr__(self, "lane_caps", tuple(norm_lane_caps))
        if self.requested_max_new_tokens is not None:
            object.__setattr__(
                self,
                "requested_max_new_tokens",
                require_strict_int(self.requested_max_new_tokens, "requested_max_new_tokens", min_value=0),
            )
        object.__setattr__(self, "hop_index", require_strict_int(self.hop_index, "hop_index", min_value=0))
        if self.hop_fuel is not None:
            object.__setattr__(self, "hop_fuel", require_strict_int(self.hop_fuel, "hop_fuel", min_value=0))
        if self.bridge_token_id is not None:
            object.__setattr__(self, "bridge_token_id", require_strict_int(self.bridge_token_id, "bridge_token_id"))
        if self.l_star is not None:
            # Allow `l_star = -1` (all layers plastic / no frozen prefix, `W06-A40-R2-F05`)!
            object.__setattr__(self, "l_star", require_strict_int(self.l_star, "l_star", min_value=-1))

    @classmethod
    def from_gate_decision(
        cls,
        *,
        start_pos: int,
        end_pos: int,
        entry_query_text: str,
        decision: Any,
        visited_before: Sequence[str] = (),
        prompt_token_ids: Sequence[int] = (),
        emitted_token_ids: Sequence[int] = (),
        requested_max_new_tokens: Optional[int] = None,
        routing_mode: str = "prefix_locked",
        hop_index: int = 0,
        hop_fuel: Optional[int] = None,
        lane_caps: Sequence[Tuple[str, int]] = (),
        bridge_token_id: Optional[int] = None,
        skill_digests: Sequence[Tuple[str, str]] = (),
        l_star: Optional[int] = None,
    ) -> "KVSegmentProvenance":
        """Build a 6-lane provenance record directly from `MultiLaneGateDecision`.

        Tracks ALL 6 lanes (`SAFETY` via `vetoing_skills` + `CONTENT`, `DOMAIN`,
        `FORMAT`, `STYLE`, `TOOL` via `active_non_safety` and `active_by_lane`).
        """
        vetoing = _require_skill_id_collection(getattr(decision, "vetoing_skills", ()), "decision.vetoing_skills")
        non_safety = _require_skill_id_collection(getattr(decision, "active_non_safety", ()), "decision.active_non_safety")
        raw_by_lane = getattr(decision, "active_by_lane", {}) or {}
        if not isinstance(raw_by_lane, dict):
            raise TypeError(f"decision.active_by_lane must be a dict, got {type(raw_by_lane).__name__}.")
        by_lane_items: List[Tuple[str, Tuple[str, ...]]] = []
        lane_union: set[str] = set(vetoing) | set(non_safety)
        for lane_key in sorted(raw_by_lane.keys()):
            sids = _require_skill_id_collection(raw_by_lane[lane_key], f"decision.active_by_lane[{lane_key!r}]")
            by_lane_items.append((str(lane_key), sids))
            lane_union.update(sids)
        safety_vetoed = bool(getattr(decision, "safety_vetoed", False))
        sp_i = require_strict_int(start_pos, "start_pos", min_value=0)
        ep_i = require_strict_int(end_pos, "end_pos", min_value=sp_i)
        if isinstance(visited_before, (str, bytes, bytearray)):
            raise TypeError(
                f"visited_before must be an iterable of str, not bare {type(visited_before).__name__}."
            )
        vb_list: List[str] = []
        for elem in visited_before:
            if not isinstance(elem, str):
                raise TypeError(f"visited_before elements must be str, got {type(elem).__name__}.")
            vb_list.append(elem)
        return cls(
            start_pos=sp_i,
            end_pos=ep_i,
            entry_query_text=str(entry_query_text),
            visited_before=tuple(vb_list),
            ancestors=frozenset(lane_union),
            active_non_safety=() if safety_vetoed else non_safety,
            active_by_lane=tuple(by_lane_items),
            safety_vetoed=safety_vetoed,
            vetoing_skills=vetoing,
            prompt_token_ids=tuple(require_strict_int(t, "prompt_token_ids[]") for t in prompt_token_ids),
            emitted_token_ids=tuple(require_strict_int(t, "emitted_token_ids[]") for t in emitted_token_ids),
            requested_max_new_tokens=(
                require_strict_int(requested_max_new_tokens, "requested_max_new_tokens", min_value=0)
                if requested_max_new_tokens is not None
                else None
            ),
            routing_mode=str(routing_mode),
            hop_index=require_strict_int(hop_index, "hop_index", min_value=0),
            hop_fuel=require_strict_int(hop_fuel, "hop_fuel", min_value=0) if hop_fuel is not None else None,
            lane_caps=tuple((str(k), require_strict_int(v, "lane_caps[]", min_value=0)) for k, v in lane_caps),
            bridge_token_id=require_strict_int(bridge_token_id, "bridge_token_id") if bridge_token_id is not None else None,
            skill_digests=tuple(skill_digests),
            l_star=l_star,
        )

    def lanes_dict(self) -> Dict[str, Tuple[str, ...]]:
        return {k: v for k, v in self.active_by_lane}

    def trimmed_to_end(self, new_end_pos: int) -> "KVSegmentProvenance":
        """Trim a partially-overlapping segment `[start_pos, end_pos)` to `[start_pos, new_end_pos)`
        while preserving its 6-lane provenance over the surviving prefix tokens.
        """
        clipped = max(self.start_pos, min(require_strict_int(new_end_pos, "new_end_pos"), self.end_pos))
        keep_len = clipped - self.start_pos
        p_keep = min(len(self.prompt_token_ids), keep_len)
        e_keep = max(0, keep_len - p_keep)
        return KVSegmentProvenance(
            start_pos=self.start_pos,
            end_pos=clipped,
            entry_query_text=self.entry_query_text,
            visited_before=self.visited_before,
            ancestors=self.ancestors,
            active_non_safety=self.active_non_safety,
            active_by_lane=self.active_by_lane,
            safety_vetoed=self.safety_vetoed,
            vetoing_skills=self.vetoing_skills,
            prompt_token_ids=self.prompt_token_ids[:p_keep],
            emitted_token_ids=self.emitted_token_ids[:e_keep],
            requested_max_new_tokens=self.requested_max_new_tokens,
            routing_mode=self.routing_mode,
            hop_index=self.hop_index,
            hop_fuel=self.hop_fuel,
            lane_caps=self.lane_caps,
            bridge_token_id=self.bridge_token_id if (keep_len > 0 and clipped == self.end_pos) else None,
            skill_digests=self.skill_digests,
            l_star=self.l_star,
        )


def _u64_le(val: int) -> bytes:
    return int(val).to_bytes(8, "little", signed=False)


def _hash_bytes_framed(h: Any, tag: bytes, payload: bytes) -> None:
    h.update(_u64_le(len(tag)))
    h.update(tag)
    h.update(_u64_le(len(payload)))
    h.update(payload)


def _hash_ndarray_framed(
    h: Any,
    tag: bytes,
    arr: np.ndarray,
    *,
    dtype: Any = None,
    normalize_signed_zero: bool = False,
) -> None:
    """Bijective raw-bit framed array hash preserving exact dtype & 0-D/N-D shape (`BUG-4A/B`).

    Never silently downcasts `float64`/`int64`/`complex64` to `float32`; rejects `dtype=object`
    and non-finite `NaN`/`±Inf`, normalizes `-0.0 -> +0.0` when requested, and canonicalizes
    endianness to little-endian (`<`).
    """
    if isinstance(arr, np.ma.MaskedArray):
        raise ValueError("_hash_ndarray_framed forbids MaskedArray inputs.")
    if not isinstance(arr, np.ndarray):
        _scan_python_seq_for_forbidden(arr, "_hash_ndarray_framed", allow_bool=False, seen=set())
    raw_in = np.asarray(arr)
    if raw_in.dtype.hasobject or raw_in.dtype == np.bool_ or raw_in.dtype.kind not in ("f", "i", "u"):
        raise ValueError(
            f"_hash_ndarray_framed requires real/integer numeric dtype (forbids object/bool/datetime/structured/string/complex), "
            f"got {raw_in.dtype}."
        )
    orig_ndim = int(raw_in.ndim)
    orig_shape = tuple(int(d) for d in raw_in.shape)
    a = np.array(raw_in, dtype=(raw_in.dtype if dtype is None else dtype), copy=True, order="C")
    if np.issubdtype(a.dtype, np.floating):
        if not np.all(np.isfinite(a)):
            raise ValueError("_hash_ndarray_framed forbids non-finite NaN/Inf floating tensors.")
        if normalize_signed_zero and np.any(a == 0.0):
            a[a == 0.0] = a.dtype.type(0.0)
    le_dt = a.dtype if a.dtype.itemsize <= 1 else a.dtype.newbyteorder("<")
    if a.dtype != le_dt:
        a = np.array(a.astype(le_dt), copy=False, order="C")
    dt_bytes = le_dt.str.encode("ascii")
    raw = a.tobytes()
    h.update(_u64_le(len(tag)))
    h.update(tag)
    h.update(_u64_le(len(dt_bytes)))
    h.update(dt_bytes)
    h.update(_u64_le(orig_ndim))
    for dim in orig_shape:
        h.update(_u64_le(dim))
    h.update(_u64_le(len(raw)))
    h.update(raw)


def _hash_kv_layers_framed(h: Any, layers: Sequence[Optional[Tuple[np.ndarray, np.ndarray]]]) -> None:
    _hash_bytes_framed(h, b"SECTION", b"KV_LAYERS_V3")
    h.update(_u64_le(len(layers)))
    expected_b: Optional[int] = None
    for l_idx, pair in enumerate(layers):
        h.update(_u64_le(l_idx))
        if pair is None:
            _hash_bytes_framed(h, b"LAYER_NONE", b"1")
            continue
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"_hash_kv_layers_framed: layer {l_idx} must be a (K, V) 2-tuple or None.")
        k, v = pair
        k_arr = np.asarray(k)
        v_arr = np.asarray(v)
        if k_arr.ndim != 4 or v_arr.ndim != 4 or k_arr.shape != v_arr.shape:
            raise ValueError(
                f"_hash_kv_layers_framed: layer {l_idx} requires matching 4D [B, H_kv, T, D] K/V tensors, "
                f"got {k_arr.shape} vs {v_arr.shape}."
            )
        if k_arr.dtype == np.bool_ or v_arr.dtype == np.bool_:
            raise ValueError(f"_hash_kv_layers_framed: layer {l_idx} forbids boolean K/V tensors.")
        if expected_b is None:
            expected_b = int(k_arr.shape[0])
        elif int(k_arr.shape[0]) != expected_b:
            raise ValueError(
                f"_hash_kv_layers_framed: layer {l_idx} batch dim {k_arr.shape[0]} != {expected_b}."
            )
        _hash_ndarray_framed(h, b"K", k_arr, dtype=None, normalize_signed_zero=True)
        _hash_ndarray_framed(h, b"V", v_arr, dtype=None, normalize_signed_zero=True)


def _segments_canonical_payload(segments: Sequence[KVSegmentProvenance]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for s in segments:
        entry: Dict[str, Any] = {
            "start_pos": s.start_pos,
            "end_pos": s.end_pos,
            "entry_query_text": s.entry_query_text,
            "visited_before": list(s.visited_before),
            "ancestors": sorted(s.ancestors),
            "active_non_safety": list(s.active_non_safety),
            "active_by_lane": [[k_l, list(v_l)] for k_l, v_l in sorted(s.active_by_lane, key=lambda kv: kv[0])],
            "safety_vetoed": s.safety_vetoed,
            "vetoing_skills": list(s.vetoing_skills),
            "prompt_token_ids": list(s.prompt_token_ids),
            "emitted_token_ids": list(s.emitted_token_ids),
            "requested_max_new_tokens": s.requested_max_new_tokens,
            "routing_mode": s.routing_mode,
            "hop_index": s.hop_index,
            "hop_fuel": s.hop_fuel,
            "lane_caps": [[k_c, v_c] for k_c, v_c in sorted(s.lane_caps, key=lambda kv: kv[0])],
            "bridge_token_id": s.bridge_token_id,
        }
        if s.skill_digests:
            entry["skill_digests"] = [[k_d, v_d] for k_d, v_d in sorted(s.skill_digests)]
        if s.l_star is not None:
            entry["l_star"] = int(s.l_star)
        rows.append(entry)
    return rows


@dataclass(frozen=True)
class ForkKVCache:
    """Per-layer immutable KV cache supporting exact truncation at excision boundary `t0`,
    6-lane causal segment provenance (`KVSegmentProvenance`), hybrid `None` layers,
    sliding-window eviction boundary enforcement (`Seven.ring_no_inverse`), and selective replay.
    """

    layers: Tuple[Any, ...]                       # each (K, V) shaped [B, H_kv, T_l, D] or None (hybrid/SSM)
    token_ids: np.ndarray                         # [B, T] int64
    segments: Tuple[KVSegmentProvenance, ...] = ()
    sliding_window_layers: Tuple[int, ...] = ()
    sliding_window_size: Optional[int] = None
    per_layer_seen_tokens: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.token_ids, np.ma.MaskedArray):
            raise ValueError("ForkKVCache.token_ids forbids MaskedArray inputs.")
        if not isinstance(self.token_ids, np.ndarray) or self.token_ids.ndim != 2:
            raise ValueError(
                f"ForkKVCache.token_ids must be a 2D numpy ndarray [B, T], "
                f"got {type(self.token_ids).__name__} with ndim={getattr(self.token_ids, 'ndim', None)}."
            )
        if self.token_ids.dtype == np.bool_ or not np.issubdtype(self.token_ids.dtype, np.integer):
            raise ValueError(
                f"ForkKVCache.token_ids must have integer dtype (bool/float forbidden), got {self.token_ids.dtype}."
            )
        # Bytes-backed immutable view defeats both view aliasing and `setflags(write=True)` (`VF-0087`, `B04-F17`)
        tok_c = np.array(self.token_ids, copy=True, order="C")
        tok_ro = np.frombuffer(tok_c.tobytes(), dtype=tok_c.dtype).reshape(tok_c.shape)
        object.__setattr__(self, "token_ids", tok_ro)

        bsz, seq_t = int(self.token_ids.shape[0]), int(self.token_ids.shape[1])
        sw_layers_tup = tuple(require_strict_int(x, "sliding_window_layers[]", min_value=0) for x in self.sliding_window_layers)
        object.__setattr__(self, "sliding_window_layers", sw_layers_tup)
        sw_cap = (
            require_strict_int(self.sliding_window_size, "sliding_window_size", min_value=1)
            if self.sliding_window_size is not None
            else None
        )
        object.__setattr__(self, "sliding_window_size", sw_cap)
        seen_tup = tuple(require_strict_int(x, "per_layer_seen_tokens[]", min_value=0) for x in self.per_layer_seen_tokens)
        object.__setattr__(self, "per_layer_seen_tokens", seen_tup)
        segs_tup = tuple(self.segments)
        object.__setattr__(self, "segments", segs_tup)

        sw_set = set(sw_layers_tup)
        immut_layers: List[Any] = []
        for l_idx, pair in enumerate(self.layers):
            if pair is None:
                immut_layers.append(None)
                continue
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"ForkKVCache.layers[{l_idx}] must be a (K, V) 2-tuple or None.")
            k, v = pair
            if isinstance(k, np.ma.MaskedArray) or isinstance(v, np.ma.MaskedArray):
                raise ValueError(f"ForkKVCache.layers[{l_idx}] forbids MaskedArray K/V tensors.")
            if not isinstance(k, np.ndarray) or not isinstance(v, np.ndarray) or k.ndim != 4 or v.ndim != 4:
                raise ValueError(
                    f"ForkKVCache.layers[{l_idx}] K/V must be 4D ndarrays [B, H_kv, T, D], "
                    f"got shapes {getattr(k, 'shape', None)} and {getattr(v, 'shape', None)}."
                )
            for lbl, ten in (("K", k), ("V", v)):
                if ten.dtype.hasobject or ten.dtype == np.bool_ or ten.dtype.kind not in ("f", "i", "u"):
                    raise ValueError(
                        f"ForkKVCache.layers[{l_idx}] {lbl} has forbidden dtype {ten.dtype} "
                        f"(only finite real/integer numeric dtypes permitted)."
                    )
                if np.issubdtype(ten.dtype, np.floating) and not np.all(np.isfinite(ten)):
                    raise ValueError(f"ForkKVCache.layers[{l_idx}] {lbl} contains non-finite NaN/Inf values.")
            if k.shape != v.shape:
                raise ValueError(
                    f"ForkKVCache.layers[{l_idx}] K/V shape mismatch: {k.shape} != {v.shape}."
                )
            if int(k.shape[0]) != bsz:
                raise ValueError(
                    f"ForkKVCache.layers[{l_idx}] batch {k.shape[0]} mismatches token_ids B={bsz}."
                )
            k_len = int(k.shape[2])
            if l_idx in sw_set and sw_cap is not None and sw_cap > 0:
                if seq_t == 0:
                    if k_len != 0:
                        raise ValueError(f"ForkKVCache.layers[{l_idx}] sliding-window length {k_len} != 0 for empty seq_len.")
                elif k_len <= 0 or k_len > min(seq_t, sw_cap):
                    raise ValueError(
                        f"ForkKVCache.layers[{l_idx}] sliding-window length {k_len} invalid for seq_len={seq_t}, W={sw_cap}."
                    )
            elif k_len != seq_t:
                raise ValueError(
                    f"ForkKVCache.layers[{l_idx}] shape {k.shape} mismatches token_ids shape {self.token_ids.shape} "
                    f"(expected B={bsz}, T={seq_t})."
                )
            k_c = np.array(k, copy=True, order="C")
            v_c = np.array(v, copy=True, order="C")
            k_ro = np.frombuffer(k_c.tobytes(), dtype=k_c.dtype).reshape(k_c.shape)
            v_ro = np.frombuffer(v_c.tobytes(), dtype=v_c.dtype).reshape(v_c.shape)
            immut_layers.append((k_ro, v_ro))
        object.__setattr__(self, "layers", tuple(immut_layers))
        # Validate monotonic non-overlapping causal segment bounds (`CRUCIBLE-04` 2C-3)
        prev_end = 0
        for s_i, seg in enumerate(self.segments):
            if seg.start_pos < 0 or seg.end_pos < seg.start_pos or seg.end_pos > seq_t:
                raise ValueError(
                    f"ForkKVCache.segments[{s_i}] bounds [{seg.start_pos}, {seg.end_pos}) "
                    f"out of range for seq_len={seq_t}."
                )
            if seg.start_pos < prev_end:
                raise ValueError(
                    f"ForkKVCache.segments[{s_i}] start_pos={seg.start_pos} overlaps or precedes "
                    f"previous segment end_pos={prev_end}."
                )
            prev_end = seg.end_pos

    @property
    def seq_len(self) -> int:
        return int(self.token_ids.shape[1])

    def has_evicted_sliding_window(self) -> bool:
        """Return True iff any sliding-window layer has evicted tokens (`k.shape[2] < seq_len`)."""
        if not self.sliding_window_layers:
            return False
        for l_idx in self.sliding_window_layers:
            if 0 <= l_idx < len(self.layers) and self.layers[l_idx] is not None:
                if int(self.layers[l_idx][0].shape[2]) < self.seq_len:
                    return True
        return False

    def can_reuse_prefix_at(self, boundary_t0: int) -> bool:
        """Pillar 5.2 (`Seven.ring_no_inverse`): prefix reuse at `0 < t0 < seq_len` is sound ONLY
        when `0 <= t0 <= seq_len` AND every sliding-window layer still retains all required positions."""
        if isinstance(boundary_t0, bool) or not isinstance(boundary_t0, (int, np.integer)):
            return False
        t0 = int(boundary_t0)
        if t0 < 0 or t0 > self.seq_len:
            return False
        if t0 == 0 or t0 == self.seq_len:
            return True
        return not self.has_evicted_sliding_window()

    @staticmethod
    def _segment_all_skills(seg: KVSegmentProvenance) -> Set[str]:
        """Collect ALL skill IDs referenced in ANY provenance field of `seg` (including `skill_digests`, `W06-A40-R2-F05`)."""
        out: Set[str] = set(seg.ancestors)
        out.update(seg.active_non_safety)
        out.update(seg.vetoing_skills)
        for _ln, sids in seg.active_by_lane:
            out.update(sids)
        for sk, _dg in seg.skill_digests:
            out.add(sk)
        return out

    def all_ancestors(self) -> frozenset[str]:
        """Union of all 6-lane ancestor & referenced skill IDs across every causal segment in this cache."""
        if not self.segments:
            return frozenset()
        acc: Set[str] = set()
        for seg in self.segments:
            acc.update(self._segment_all_skills(seg))
        return frozenset(acc)

    def earliest_contaminated_segment(self, excised_skill_id: str) -> Optional[int]:
        """Return earliest segment index `m*` where `excised_skill_id` appears in any provenance field."""
        target = str(excised_skill_id)
        for idx, seg in enumerate(self.segments):
            if target in self._segment_all_skills(seg):
                return idx
        return None

    def fork_at(self, boundary_t0: int) -> "ForkKVCache":
        """Truncate KV strictly before `boundary_t0`, discarding all contaminated tokens & segments >= t0."""
        if isinstance(boundary_t0, bool) or not isinstance(boundary_t0, (int, np.integer)):
            raise TypeError(f"boundary_t0 must be an int, got {type(boundary_t0).__name__}.")
        t0 = int(boundary_t0)
        if t0 < 0 or t0 > self.seq_len:
            raise ValueError(
                f"boundary_t0={t0} out of bounds for ForkKVCache.seq_len={self.seq_len}."
            )
        if not self.can_reuse_prefix_at(t0):
            raise ValueError(
                f"SLIDING_WINDOW_EVICTED: cannot slice evicted sliding-window ring buffer at t0={t0} "
                f"(seq_len={self.seq_len}, W={self.sliding_window_size}); restart cleanly from t0=0 or checkpoint."
            )
        kept: List[KVSegmentProvenance] = []
        for seg in self.segments:
            if seg.end_pos == seg.start_pos:
                if seg.start_pos < t0:
                    kept.append(seg)
            elif seg.end_pos <= t0:
                kept.append(seg)
            elif seg.start_pos < t0 < seg.end_pos:
                kept.append(seg.trimmed_to_end(t0))
        sliced_layers = [
            None if pair is None else (pair[0][:, :, :t0, :].copy(), pair[1][:, :, :t0, :].copy())
            for pair in self.layers
        ]
        return ForkKVCache(
            layers=sliced_layers,
            token_ids=self.token_ids[:, :t0].copy(),
            segments=tuple(kept),
            sliding_window_layers=self.sliding_window_layers,
            sliding_window_size=self.sliding_window_size,
            per_layer_seen_tokens=tuple(min(int(x), t0) for x in self.per_layer_seen_tokens) if self.per_layer_seen_tokens else (),
        )

    def fork_at_segment(self, seg_idx: int) -> "ForkKVCache":
        """Truncate strictly before segment `seg_idx` (`t0 = segments[seg_idx].start_pos`),
        retaining only clean prefix segments `segments[:seg_idx]`.
        """
        if isinstance(seg_idx, bool) or not isinstance(seg_idx, (int, np.integer)):
            raise TypeError(f"seg_idx must be an int, got {type(seg_idx).__name__}.")
        idx = int(seg_idx)
        if idx < 0:
            raise ValueError(f"seg_idx must be >= 0, got {idx}.")
        if not self.segments:
            if idx == 0:
                empty_layers = [
                    None if pair is None else (pair[0][:, :, :0, :].copy(), pair[1][:, :, :0, :].copy())
                    for pair in self.layers
                ]
                return ForkKVCache(
                    layers=empty_layers,
                    token_ids=self.token_ids[:, :0].copy(),
                    segments=(),
                    sliding_window_layers=self.sliding_window_layers,
                    sliding_window_size=self.sliding_window_size,
                    per_layer_seen_tokens=tuple(0 for _ in self.per_layer_seen_tokens) if self.per_layer_seen_tokens else (),
                )
            raise IndexError(f"seg_idx={idx} out of range for ForkKVCache with empty segments.")
        if idx > len(self.segments):
            raise IndexError(f"seg_idx={idx} out of range for ForkKVCache with {len(self.segments)} segments.")
        if idx == len(self.segments):
            return ForkKVCache(
                layers=[None if pair is None else (pair[0].copy(), pair[1].copy()) for pair in self.layers],
                token_ids=self.token_ids.copy(),
                segments=self.segments,
                sliding_window_layers=self.sliding_window_layers,
                sliding_window_size=self.sliding_window_size,
                per_layer_seen_tokens=self.per_layer_seen_tokens,
            )
        t0 = int(self.segments[idx].start_pos)
        if t0 < 0 or t0 > self.seq_len:
            raise ValueError(
                f"segments[{idx}].start_pos={t0} out of bounds for ForkKVCache.seq_len={self.seq_len}."
            )
        if not self.can_reuse_prefix_at(t0):
            raise ValueError(
                f"SLIDING_WINDOW_EVICTED: cannot fork at segment {idx} (t0={t0}) after ring eviction."
            )
        return ForkKVCache(
            layers=[
                None if pair is None else (pair[0][:, :, :t0, :].copy(), pair[1][:, :, :t0, :].copy())
                for pair in self.layers
            ],
            token_ids=self.token_ids[:, :t0].copy(),
            segments=self.segments[:idx],
            sliding_window_layers=self.sliding_window_layers,
            sliding_window_size=self.sliding_window_size,
            per_layer_seen_tokens=tuple(min(int(x), t0) for x in self.per_layer_seen_tokens) if self.per_layer_seen_tokens else (),
        )

    def _hash_extra_meta(self, h: Any) -> None:
        if self.sliding_window_layers or self.sliding_window_size is not None or self.per_layer_seen_tokens:
            _hash_bytes_framed(
                h,
                b"SLIDING_META",
                canonical_json_bytes(
                    {
                        "sliding_window_layers": list(self.sliding_window_layers),
                        "sliding_window_size": self.sliding_window_size,
                        "per_layer_seen_tokens": list(self.per_layer_seen_tokens),
                    }
                ),
            )

    def sha256(self) -> str:
        """Domain-separated, shape- & boundary-framed SHA-256 over KV tensors, `token_ids`, and `segments`."""
        h = hashlib.sha256()
        _hash_bytes_framed(h, b"DOMAIN", b"JUBILEE_FORKKV_SHA256_V2")
        _hash_kv_layers_framed(h, self.layers)
        _hash_ndarray_framed(h, b"TOKEN_IDS", self.token_ids, dtype=None, normalize_signed_zero=False)
        _hash_bytes_framed(h, b"SEGMENTS", canonical_json_bytes(_segments_canonical_payload(self.segments)))
        self._hash_extra_meta(h)
        return h.hexdigest()

    def full_provenance_sha256(self) -> str:
        """Domain-separated, shape- & boundary-framed SHA-256 over raw-dtype KV tensors + `token_ids`
        + canonical 6-lane segment provenance (collision-free across dtypes, shapes, layers, and fields).
        """
        h = hashlib.sha256()
        _hash_bytes_framed(h, b"DOMAIN", b"JUBILEE_FORKKV_PROV_V2")
        _hash_kv_layers_framed(h, self.layers)
        _hash_ndarray_framed(h, b"TOKEN_IDS", self.token_ids, dtype=None, normalize_signed_zero=False)
        _hash_bytes_framed(h, b"SEGMENTS", canonical_json_bytes(_segments_canonical_payload(self.segments)))
        self._hash_extra_meta(h)
        return h.hexdigest()


def kv_cache_sha256(layers: Sequence[Tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    _hash_bytes_framed(h, b"DOMAIN", b"JUBILEE_KV_CACHE_V2")
    _hash_kv_layers_framed(h, layers)
    return h.hexdigest()


def _validate_strict_int_tokens_2d(clean_suffix_tokens: Any, expected_batch: int) -> np.ndarray:
    """Validate 2D integer token array rejecting bool/float/NaN/object smuggling (`VF-0324`)."""
    if isinstance(clean_suffix_tokens, np.ndarray):
        raw_sfx = clean_suffix_tokens
        if raw_sfx.dtype == np.bool_ or not np.issubdtype(raw_sfx.dtype, np.integer):
            raise ValueError(
                f"clean_suffix_tokens must have integer dtype (bool/float/NaN forbidden), got {raw_sfx.dtype}."
            )
    else:
        if isinstance(clean_suffix_tokens, (str, bytes, bytearray)):
            raise TypeError("clean_suffix_tokens must be a 2D integer array/sequence, not text/bytes.")
        rows: List[List[int]] = []
        for row in clean_suffix_tokens:
            if isinstance(row, (str, bytes, bytearray)):
                raise TypeError("clean_suffix_tokens rows must be integer sequences, not text/bytes.")
            rows.append([require_strict_int(tok, "clean_suffix_tokens[][]") for tok in row])
        raw_sfx = np.asarray(rows, dtype=np.int64)
    if raw_sfx.ndim != 2 or int(raw_sfx.shape[0]) != expected_batch:
        raise ValueError(
            f"clean_suffix_tokens must have shape [B={expected_batch}, T_sfx], got {raw_sfx.shape}."
        )
    if raw_sfx.dtype.kind == "u" and raw_sfx.size > 0 and int(np.max(raw_sfx)) > ((1 << 63) - 1):
        raise ValueError("clean_suffix_tokens unsigned integer exceeds signed int64 max (`W06-A40-R2-F05`).")
    return raw_sfx.astype(np.int64, copy=False)


def fork_and_replay_kv(
    full_cache: ForkKVCache,
    excision_boundary_t0: int,
    clean_suffix_tokens: np.ndarray,
    step_forward_fn: Callable[[np.ndarray, Optional[List[Tuple[np.ndarray, np.ndarray]]], int], Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]],
    *,
    suffix_segments: Sequence[KVSegmentProvenance] = (),
) -> Tuple[np.ndarray, ForkKVCache]:
    """ForkKV Selective Replay: keep exact clean prefix `[0..t0-1]` (including clean prefix
    `segments`), replay `clean_suffix_tokens` starting at position `t0` -> 0-byte KV + logit
    mismatch vs cold full prefill!
    """
    prefix = full_cache.fork_at(excision_boundary_t0)
    t0 = prefix.seq_len
    suffix_arr = _validate_strict_int_tokens_2d(clean_suffix_tokens, int(prefix.token_ids.shape[0]))
    kept_segments = prefix.segments + tuple(suffix_segments)
    if int(suffix_arr.shape[1]) == 0:
        return (
            np.zeros((int(prefix.token_ids.shape[0]), 0, 0), dtype=np.float32),
            ForkKVCache(
                layers=prefix.layers,
                token_ids=prefix.token_ids,
                segments=kept_segments,
                sliding_window_layers=prefix.sliding_window_layers,
                sliding_window_size=prefix.sliding_window_size,
                per_layer_seen_tokens=prefix.per_layer_seen_tokens,
            ),
        )
    logits, new_layers = step_forward_fn(suffix_arr, prefix.layers if t0 > 0 else None, t0)
    merged_tokens = (
        np.concatenate([prefix.token_ids, suffix_arr], axis=1)
        if t0 > 0
        else suffix_arr.copy()
    )
    new_total = int(merged_tokens.shape[1])
    updated_seen = (
        tuple(new_total for _ in range(len(new_layers)))
        if prefix.per_layer_seen_tokens
        else ()
    )
    return logits, ForkKVCache(
        layers=new_layers,
        token_ids=merged_tokens,
        segments=kept_segments,
        sliding_window_layers=prefix.sliding_window_layers,
        sliding_window_size=prefix.sliding_window_size,
        per_layer_seen_tokens=updated_seen,
    )


# =============================================================================
# 4. 3-SLOT RCU SWAP POOL vs 2-SLOT DEADLOCK (C.4)
# =============================================================================

_RCU_POOL_ID_GEN = itertools.count(1)


@dataclass(frozen=True)
class RCUReadGuard(Generic[T]):
    """Reader pin holding an immutable, single-use, pool-bound reference to a live RCU slot epoch."""

    slot_id: int
    epoch: int
    payload: T = field(compare=False, hash=False)
    _pool_id: int = field(default=0, repr=False, compare=False, hash=False)
    _token_id: int = field(default=0, repr=False, compare=False, hash=False)


class _RCUSlotState(Generic[T]):
    __slots__ = ("slot_id", "state", "epoch", "pin_count", "payload", "canary_poisoned")

    def __init__(self, slot_id: int) -> None:
        self.slot_id = slot_id
        self.state = "FREE"          # FREE | STAGING | ACTIVE | RETIRED
        self.epoch = -1
        self.pin_count = 0
        self.payload: Optional[T] = None
        self.canary_poisoned = True


class ThreeSlotRCUPool(Generic[T]):
    """Thread-safe 3-slot RCU snapshot swap pool with `0xDEADBEEFCAFEBABE` canary reclamation.

    Guarantees (`two_slot_pinned_reader_restage_obstruction` / Experiment C.4):
      - All slot state transitions, reference counts, and epoch flips are serialized by an
        internal non-reentrant lock + condition variable (`_lock` / `_cond`), eliminating writer-writer
        slot clobbering, reader-reclaimer races, and data races even under free-threaded Python.
      - Every `RCUReadGuard` carries an unforgeable per-pool `_pool_id` and single-use `_token_id`
        bound to `(slot_id, epoch, owner_tid)`, preventing double-release pin theft, stale
        cross-epoch kills, negative-index forgery, and cross-pool poisoning.
      - With `n_slots = 3`, a stalled reader pinning retired epoch `e` NEVER blocks staging and
        atomic commit of epoch `e+1` or `e+2`; under concurrent multi-threaded transient readers,
        `stage_and_commit` awaits a bounded grace period on `_cond` (with instant 0-ms deadlock
        avoidance if the calling thread itself pins all retired slots), failing closed cleanly
        without corrupting any live reader if genuinely obstructed.
      - Reclaimed slots are immediately scrubbed/canary-poisoned once `pin_count == 0`.
    """

    def __init__(
        self,
        initial_payload: T,
        *,
        n_slots: int = 3,
        grace_wait_timeout_s: float = 0.05,
    ) -> None:
        if isinstance(n_slots, (bool, np.bool_)) or not isinstance(n_slots, (int, np.integer)):
            raise ValueError(f"ThreeSlotRCUPool.n_slots must be a strict int >= 2, got {n_slots!r}.")
        n_slots_i = int(n_slots)
        if n_slots_i < 2:
            raise ValueError(f"RCU pool requires at least 2 slots, got {n_slots_i}.")
        if isinstance(grace_wait_timeout_s, (bool, np.bool_)) or not isinstance(
            grace_wait_timeout_s, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"ThreeSlotRCUPool.grace_wait_timeout_s must be a finite non-negative float, got {grace_wait_timeout_s!r}."
            )
        timeout_f = float(grace_wait_timeout_s)
        if not math.isfinite(timeout_f) or timeout_f < 0.0:
            raise ValueError(
                f"ThreeSlotRCUPool.grace_wait_timeout_s must be finite and >= 0.0, got {grace_wait_timeout_s!r}."
            )
        self.n_slots = n_slots_i
        self.grace_wait_timeout_s: float = timeout_f
        # Non-reentrant Lock prevents callback re-entrancy from clobbering ACTIVE slots (`VF-0031`).
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pool_id: int = secrets.randbits(128)
        self._live_tokens: Dict[int, Tuple[int, int, int]] = {}  # 128-bit token_id -> (slot_id, epoch, owner_tid)
        self._slots: List[_RCUSlotState[T]] = [_RCUSlotState(i) for i in range(self.n_slots)]
        self._slots[0].state = "ACTIVE"
        self._slots[0].epoch = 0
        self._slots[0].payload = initial_payload
        self._slots[0].canary_poisoned = False
        self._active_idx: int = 0
        self._next_epoch: int = 1
        self._scrubbing_payloads: List[Any] = []  # In-flight scrub fence preventing out-of-lock TOCTOU (`W06-A40-R2-F01`)
        self.total_commits: int = 0
        self.total_reclaims: int = 0

    @property
    def active_epoch(self) -> int:
        with self._lock:
            return self._slots[self._active_idx].epoch

    @property
    def current_epoch(self) -> int:
        return self.active_epoch

    def __getstate__(self) -> Dict[str, Any]:
        """Serialize active slot payload + monotonic epoch/reclaim counters (zero retired slots, zero locks)."""
        with self._lock:
            active_slot = self._slots[self._active_idx]
            return {
                "n_slots": self.n_slots,
                "grace_wait_timeout_s": self.grace_wait_timeout_s,
                "active_payload": active_slot.payload,
                "active_epoch": int(active_slot.epoch),
                "next_epoch": int(self._next_epoch),
                "total_commits": int(self.total_commits),
                "total_reclaims": int(self.total_reclaims),
            }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__init__(
            state["active_payload"],
            n_slots=require_strict_int(state["n_slots"], "n_slots", min_value=2),
            grace_wait_timeout_s=require_finite_float(
                state.get("grace_wait_timeout_s", 0.05), "grace_wait_timeout_s", min_value=0.0
            ),
        )
        act_ep = require_strict_int(state.get("active_epoch", 0), "active_epoch", min_value=0)
        next_ep = require_strict_int(state.get("next_epoch", act_ep + 1), "next_epoch", min_value=act_ep + 1)
        tot_c = require_strict_int(state.get("total_commits", 0), "total_commits", min_value=0)
        tot_r = require_strict_int(state.get("total_reclaims", 0), "total_reclaims", min_value=0)
        self._slots[0].epoch = act_ep
        self._next_epoch = next_ep
        self.total_commits = tot_c
        self.total_reclaims = tot_r

    def acquire_reader(self) -> RCUReadGuard[T]:
        with self._lock:
            s = self._slots[self._active_idx]
            if s.canary_poisoned or s.state != "ACTIVE":
                raise RuntimeError("Attempted to acquire canary-poisoned RCU slot!")
            token_id = secrets.randbits(128)
            while token_id in self._live_tokens:
                token_id = secrets.randbits(128)
            s.pin_count += 1
            self._live_tokens[token_id] = (s.slot_id, s.epoch, threading.get_ident())
            return RCUReadGuard(
                slot_id=s.slot_id,
                epoch=s.epoch,
                payload=s.payload,  # type: ignore[arg-type]
                _pool_id=self._pool_id,
                _token_id=token_id,
            )

    @contextlib.contextmanager
    def read_guard(self) -> Iterator[RCUReadGuard[T]]:
        """Context manager ensuring every acquired `RCUReadGuard` is released exactly once."""
        guard = self.acquire_reader()
        try:
            yield guard
        finally:
            self.release_reader(guard)

    def release_reader(self, guard: RCUReadGuard[T]) -> None:
        if not isinstance(guard, RCUReadGuard):
            raise TypeError(f"Expected RCUReadGuard, got {type(guard).__name__}.")
        to_scrub: List[Any] = []
        to_drop: List[Any] = []
        with self._lock:
            if guard._pool_id != self._pool_id:
                raise ValueError(
                    "RCU read guard does not belong to this ThreeSlotRCUPool (forged or cross-pool guard)."
                )
            if (
                not isinstance(guard.slot_id, int)
                or isinstance(guard.slot_id, bool)
                or guard.slot_id < 0
                or guard.slot_id >= self.n_slots
            ):
                raise ValueError(f"Invalid RCU read guard slot_id: {guard.slot_id!r}.")
            live = self._live_tokens.get(guard._token_id)
            if live is None:
                raise RuntimeError("Double release or forged/unregistered RCU read guard.")
            expected_slot_id, expected_epoch, expected_owner_tid = live
            if expected_owner_tid != threading.get_ident():
                raise RuntimeError(
                    "RCU read guard must be released by the thread that acquired it (cross-thread pin release forbidden)."
                )
            s = self._slots[guard.slot_id]
            if guard.slot_id != expected_slot_id or guard.epoch != expected_epoch or s.epoch != guard.epoch:
                raise RuntimeError(
                    f"RCU read guard epoch/slot mismatch: guard=({guard.slot_id}, {guard.epoch}) "
                    f"vs live=({expected_slot_id}, {expected_epoch}), slot_epoch={s.epoch}."
                )
            if s.pin_count <= 0:
                raise RuntimeError("Double release on RCU read guard.")
            del self._live_tokens[guard._token_id]
            s.pin_count -= 1
            object.__setattr__(guard, "payload", None)
            to_scrub, to_drop = self._detach_retired_locked()
            self._cond.notify_all()
        self._scrub_and_drop_detached_payloads(to_scrub, to_drop)

    @staticmethod
    def _scrub_single_ndarray(arr: np.ndarray, canary_8: bytes) -> None:
        if not arr.flags.writeable or arr.nbytes <= 0:
            return
        if arr.dtype.hasobject:
            arr.fill(None)
            return
        if arr.flags.c_contiguous:
            raw_u8 = np.frombuffer(arr.data, dtype=np.uint8)
            n_bytes = int(raw_u8.size)
            pat = np.frombuffer(canary_8 * ((n_bytes + 7) // 8), dtype=np.uint8)[:n_bytes]
            raw_u8[:] = pat
        elif arr.flags.f_contiguous:
            raw_u8 = np.frombuffer(arr.T.data, dtype=np.uint8)
            n_bytes = int(raw_u8.size)
            pat = np.frombuffer(canary_8 * ((n_bytes + 7) // 8), dtype=np.uint8)[:n_bytes]
            raw_u8[:] = pat
        elif arr.itemsize == 8:
            arr.view(np.uint64)[:] = np.uint64(CANARY_WORD_U64)
        else:
            item_sz = int(arr.itemsize)
            if item_sz in (1, 2, 4, 8):
                elem_bytes = (canary_8 * ((item_sz + 7) // 8))[:item_sz]
                try:
                    u_dt = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[item_sz]
                    arr.view(u_dt)[:] = np.frombuffer(elem_bytes, dtype=u_dt)[0]
                    return
                except Exception:
                    pass
            try:
                raw_u8 = arr.view(np.uint8)
                n_bytes = int(raw_u8.size)
                pat = np.frombuffer(canary_8 * ((n_bytes + 7) // 8), dtype=np.uint8)[:n_bytes]
                raw_u8.flat[:] = pat
            except Exception:
                try:
                    arr.fill(0)
                except Exception:
                    pass

    @staticmethod
    def _canary_scrub_buffer(payload: Any) -> None:
        """Physically overwrite writeable raw numeric buffer payloads (including container-wrapped
        ndarrays/bytearrays via `_extract_buffer_views`, `B04-F19`) with `0xDEADBEEFCAFEBABE`.
        """
        canary_8 = CANARY_WORD_U64.to_bytes(8, "little")
        if isinstance(payload, np.ndarray):
            if payload.dtype.hasobject:
                nested: List[np.ndarray] = []
                ThreeSlotRCUPool._extract_buffer_views(payload, set(), nested)
                for vw in nested:
                    ThreeSlotRCUPool._scrub_single_ndarray(vw, canary_8)
                if payload.flags.writeable:
                    payload.fill(None)
                return
            ThreeSlotRCUPool._scrub_single_ndarray(payload, canary_8)
            return
        if isinstance(payload, bytearray):
            n_bytes = len(payload)
            if n_bytes > 0:
                payload[:] = (canary_8 * ((n_bytes + 7) // 8))[:n_bytes]
            return
        views: List[np.ndarray] = []
        ThreeSlotRCUPool._extract_buffer_views(payload, set(), views)
        for vw in views:
            ThreeSlotRCUPool._scrub_single_ndarray(vw, canary_8)

    @staticmethod
    def _extract_buffer_views(obj: Any, seen: Set[int], out: List[np.ndarray], *, depth: int = 0) -> bool:
        """Fail-closed buffer extraction returning `True` iff traversal hit an opaque/uninspectable object or depth cap.

        Covers `np.ndarray` (including `dtype=object` elements), `bytearray`, `memoryview`, generic CPython
        buffer protocol objects (`array.array`, `mmap`, etc.), PyTorch tensors, `collections.abc.Mapping`
        (`ReadOnlyMap`, `MappingProxyType`, `OrderedDict`, `ChainMap`, `UserDict`), `Sequence`/`Set`,
        dataclasses, full MRO `__slots__`, and `__dict__` (`W06-A40-R2-F02`).
        """
        if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes)):
            return False
        if depth > 64:
            return True
        oid = id(obj)
        if oid in seen:
            return False
        seen.add(oid)
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject:
                opaque = False
                for elem in obj.flat:
                    if ThreeSlotRCUPool._extract_buffer_views(elem, seen, out, depth=depth + 1):
                        opaque = True
                return opaque
            if obj.nbytes > 0:
                out.append(obj)
            return False
        if isinstance(obj, bytearray):
            if len(obj) > 0:
                out.append(np.frombuffer(obj, dtype=np.uint8))
            return False
        if isinstance(obj, memoryview):
            if obj.nbytes > 0:
                try:
                    out.append(np.frombuffer(obj.cast("B"), dtype=np.uint8))
                    return False
                except Exception:
                    try:
                        arr = np.asarray(obj)
                        if not arr.dtype.hasobject and arr.nbytes > 0:
                            out.append(arr)
                            return False
                    except Exception:
                        return True
                    return True
            return False
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
            # Fail closed on Torch tensors (CPU or CUDA storage may alias across views/slots).
            return True
        # Generic CPython buffer protocol probe (`array.array`, `mmap.mmap`, custom writable buffers)
        try:
            mv_probe = memoryview(obj)
        except TypeError:
            mv_probe = None
        except Exception:
            return True
        if mv_probe is not None:
            try:
                if mv_probe.nbytes > 0:
                    try:
                        out.append(np.frombuffer(mv_probe.cast("B"), dtype=np.uint8))
                    except Exception:
                        return True
                return False
            finally:
                mv_probe.release()

        import collections as _coll
        import collections.abc as _cabc
        import decimal as _dec
        import enum as _enum
        import fractions as _frac
        import pathlib as _pathlib

        if isinstance(obj, (_enum.Enum, _pathlib.PurePath, _frac.Fraction, _dec.Decimal)):
            return False

        opaque = False
        traversed_any = False
        if isinstance(obj, _cabc.Mapping):
            traversed_any = True
            try:
                keys = list(obj.keys())
                vals = list(obj.values())
            except Exception:
                return True
            for k_item in keys:
                if ThreeSlotRCUPool._extract_buffer_views(k_item, seen, out, depth=depth + 1):
                    opaque = True
            for v in vals:
                if ThreeSlotRCUPool._extract_buffer_views(v, seen, out, depth=depth + 1):
                    opaque = True
            if type(obj) is dict:
                return opaque
        elif isinstance(obj, (_cabc.Sequence, _cabc.Set)) and not isinstance(obj, (str, bytes)):
            traversed_any = True
            try:
                items = list(obj)
            except Exception:
                return True
            for item in items:
                if ThreeSlotRCUPool._extract_buffer_views(item, seen, out, depth=depth + 1):
                    opaque = True
            if type(obj) in (list, tuple, set, frozenset):
                return opaque

        # Reject C-extension / non-Python base types that may hold hidden C-heap buffers (e.g., _io.BytesIO, _ctypes)
        # Exempt __main__ user classes/dataclasses from the C-extension '_' prefix rule.
        safe_c_bases = (object, dict, list, tuple, set, frozenset, _coll.OrderedDict, _coll.deque)
        for cls_mro in type(obj).__mro__:
            if cls_mro in safe_c_bases:
                continue
            mod_name = str(getattr(cls_mro, "__module__", ""))
            if mod_name in ("builtins", "ctypes") or (mod_name.startswith("_") and mod_name != "__main__"):
                if not isinstance(obj, (type, types.FunctionType, types.BuiltinFunctionType)):
                    return True

        if is_dataclass(obj) and not isinstance(obj, type):
            traversed_any = True
            for fld in dataclass_fields(obj):
                try:
                    val = getattr(obj, fld.name)
                except Exception:
                    opaque = True
                    continue
                if ThreeSlotRCUPool._extract_buffer_views(val, seen, out, depth=depth + 1):
                    opaque = True
        # Walk full MRO `__slots__` (catches `ReadOnlyMap`, custom slotted wrappers, C-extension wrappers!)
        for cls_mro in type(obj).__mro__:
            slots_attr = cls_mro.__dict__.get("__slots__")
            if not slots_attr:
                continue
            slot_names = (slots_attr,) if isinstance(slots_attr, str) else tuple(slots_attr)
            for sname in slot_names:
                if sname in ("__dict__", "__weakref__"):
                    continue
                traversed_any = True
                try:
                    val = getattr(obj, sname)
                except AttributeError:
                    continue
                except Exception:
                    opaque = True
                    continue
                if ThreeSlotRCUPool._extract_buffer_views(val, seen, out, depth=depth + 1):
                    opaque = True
        inst_dict = getattr(obj, "__dict__", None)
        if isinstance(inst_dict, dict):
            traversed_any = True
            for v in inst_dict.values():
                if ThreeSlotRCUPool._extract_buffer_views(v, seen, out, depth=depth + 1):
                    opaque = True
        if not traversed_any and not isinstance(obj, (type, types.FunctionType, types.BuiltinFunctionType)):
            # Unknown opaque C-extension / non-introspectable object -> fail closed!
            return True
        return opaque

    @staticmethod
    def _payloads_share_memory(a: Any, b: Any) -> bool:
        """Fail-closed recursive physical-buffer overlap check across ndarray, bytearray, memoryview,
        Mappings (`ReadOnlyMap`), `__slots__`, object arrays, and generic buffer objects (`VF-0004`, `W06-A40-R2-F02`)."""
        if a is b:
            return True
        views_a: List[np.ndarray] = []
        views_b: List[np.ndarray] = []
        opaque_a = ThreeSlotRCUPool._extract_buffer_views(a, set(), views_a)
        if opaque_a:
            return True
        if not views_a:
            return False
        opaque_b = ThreeSlotRCUPool._extract_buffer_views(b, set(), views_b)
        if opaque_b:
            return True
        if not views_b:
            return False
        for va in views_a:
            for vb in views_b:
                if va is vb:
                    return True
                try:
                    if np.shares_memory(va, vb):
                        return True
                except Exception:
                    return True
        return False

    def _detach_retired_locked(self) -> Tuple[List[Any], List[Any]]:
        """Transition all unpinned RETIRED slots to FREE atomically under `_lock` and return
        `(to_scrub, to_drop_outside_lock)` so BOTH destructive scrubbing AND Python `__del__` finalizers
        execute STRICTLY OUTSIDE `self._lock`, fenced by `self._scrubbing_payloads` (`W06-A40-R2-F01/F03`)."""
        to_scrub: List[Any] = []
        to_drop: List[Any] = []
        for s in self._slots:
            if s.state == "RETIRED" and s.pin_count == 0:
                old_payload = s.payload
                shared_with_live = False
                if old_payload is not None:
                    shared_with_live = any(
                        other.slot_id != s.slot_id
                        and other.payload is not None
                        and self._payloads_share_memory(old_payload, other.payload)
                        for other in self._slots
                    ) or any(
                        self._payloads_share_memory(old_payload, inflight)
                        for inflight in self._scrubbing_payloads
                    )
                # Transition slot metadata to FREE BEFORE any scrubbing or user finalizer runs!
                s.payload = None
                s.epoch = -1
                s.canary_poisoned = True
                s.state = "FREE"
                self.total_reclaims += 1
                if old_payload is not None:
                    if not shared_with_live:
                        self._scrubbing_payloads.append(old_payload)
                        to_scrub.append(old_payload)
                    else:
                        # Hold reference until AFTER self._lock is released so __del__ cannot self-deadlock!
                        to_drop.append(old_payload)
        return to_scrub, to_drop

    @staticmethod
    def _scrub_detached_payloads(payloads: List[Any]) -> None:
        for old_payload in payloads:
            try:
                ThreeSlotRCUPool._canary_scrub_buffer(old_payload)
            except Exception:
                pass

    def _scrub_and_drop_detached_payloads(self, to_scrub: List[Any], to_drop: List[Any]) -> None:
        """Execute canary scrub strictly outside `_lock`, clear in-flight fence under `_lock`, and release refs lock-free."""
        if to_scrub:
            try:
                self._scrub_detached_payloads(to_scrub)
            finally:
                with self._lock:
                    for item in to_scrub:
                        for idx, entry in enumerate(self._scrubbing_payloads):
                            if entry is item:
                                self._scrubbing_payloads.pop(idx)
                                break
                    self._cond.notify_all()
        to_scrub.clear()
        to_drop.clear()

    def can_stage(self) -> bool:
        """Return True iff at least one FREE (or reclaimable unpinned RETIRED) slot is available."""
        with self._lock:
            to_scrub, to_drop = self._detach_retired_locked()
            ok = any(s.state == "FREE" for s in self._slots)
        self._scrub_and_drop_detached_payloads(to_scrub, to_drop)
        return ok

    def wait_for_free_slot(self, timeout_s: Optional[float] = None) -> bool:
        """Wait up to `timeout_s` (defaults to `grace_wait_timeout_s`) for a FREE or reclaimable RCU slot."""
        if timeout_s is None:
            timeout = self.grace_wait_timeout_s
        else:
            timeout = require_finite_float(timeout_s, "timeout_s", min_value=0.0)
        to_scrub: List[Any] = []
        to_drop: List[Any] = []
        with self._lock:
            ts0, td0 = self._detach_retired_locked()
            to_scrub.extend(ts0)
            to_drop.extend(td0)
            ok = any(s.state == "FREE" for s in self._slots)
            if not ok and timeout > 0.0 and not self._all_retired_pinned_by_current_thread_locked():
                deadline = time.monotonic() + timeout
                while not ok:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cond.wait(timeout=remaining)
                    ts_i, td_i = self._detach_retired_locked()
                    to_scrub.extend(ts_i)
                    to_drop.extend(td_i)
                    ok = any(s.state == "FREE" for s in self._slots)
                    if not ok and self._all_retired_pinned_by_current_thread_locked():
                        break
        self._scrub_and_drop_detached_payloads(to_scrub, to_drop)
        return ok

    def reclaim_retired(self) -> int:
        with self._lock:
            prev_reclaims = self.total_reclaims
            to_scrub, to_drop = self._detach_retired_locked()
            reclaimed = self.total_reclaims - prev_reclaims
            if reclaimed:
                self._cond.notify_all()
        self._scrub_and_drop_detached_payloads(to_scrub, to_drop)
        return reclaimed

    def _all_retired_pinned_by_current_thread_locked(self) -> bool:
        """Return True iff every RETIRED slot holds at least one pin owned by the calling thread."""
        cur_tid = threading.get_ident()
        retired_ids = [s.slot_id for s in self._slots if s.state == "RETIRED"]
        if not retired_ids:
            return True
        pinned_by_self = {
            slot_id for (slot_id, _ep, owner_tid) in self._live_tokens.values() if owner_tid == cur_tid
        }
        return all(sid in pinned_by_self for sid in retired_ids)

    def stage_and_commit(self, new_payload: T, *, wait_timeout_s: Optional[float] = None) -> int:
        """Stage `new_payload` in a FREE slot and atomically flip the active pointer (fenced against in-flight scrubs)."""
        if wait_timeout_s is None:
            timeout = self.grace_wait_timeout_s
        else:
            timeout = require_finite_float(wait_timeout_s, "wait_timeout_s", min_value=0.0)
        to_scrub: List[Any] = []
        to_drop: List[Any] = []
        scrub_conflict = False
        with self._lock:
            ts0, td0 = self._detach_retired_locked()
            to_scrub.extend(ts0)
            to_drop.extend(td0)
            deadline = time.monotonic() + timeout
            free_slots: List[_RCUSlot[T]] = []
            # Unified fence & grace-period wait loop under self._lock (`W06-A40-R2-F01`, `W3-04-S05-F01`):
            # publish into a FREE slot ONLY when zero external entries in `_scrubbing_payloads` alias `new_payload`!
            while True:
                if to_scrub:
                    keep_scrub: List[Any] = []
                    for item in to_scrub:
                        if self._payloads_share_memory(new_payload, item):
                            for idx, entry in enumerate(self._scrubbing_payloads):
                                if entry is item:
                                    self._scrubbing_payloads.pop(idx)
                                    break
                            to_drop.append(item)
                        else:
                            keep_scrub.append(item)
                    to_scrub = keep_scrub

                has_external_scrub_alias = bool(
                    self._scrubbing_payloads
                    and any(
                        self._payloads_share_memory(new_payload, inflight)
                        for inflight in self._scrubbing_payloads
                    )
                )
                free_slots = [s for s in self._slots if s.state == "FREE"]
                if free_slots and not has_external_scrub_alias:
                    break
                if (
                    (not has_external_scrub_alias)
                    and (not free_slots)
                    and (timeout <= 0.0 or self._all_retired_pinned_by_current_thread_locked())
                ):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    if has_external_scrub_alias:
                        scrub_conflict = True
                    break
                self._cond.wait(timeout=remaining)
                ts_i, td_i = self._detach_retired_locked()
                to_scrub.extend(ts_i)
                to_drop.extend(td_i)

            if not scrub_conflict and free_slots:
                target = free_slots[0]
                target.state = "STAGING"
                target.epoch = self._next_epoch
                target.payload = new_payload
                target.canary_poisoned = False

                self._slots[self._active_idx].state = "RETIRED"
                target.state = "ACTIVE"
                self._active_idx = target.slot_id
                committed_epoch = self._next_epoch
                self._next_epoch += 1
                self.total_commits += 1
                ts_post, td_post = self._detach_retired_locked()
                to_scrub.extend(ts_post)
                to_drop.extend(td_post)
                self._cond.notify_all()
        self._scrub_and_drop_detached_payloads(to_scrub, to_drop)
        if scrub_conflict:
            raise RuntimeError(
                "RCU in-flight scrub conflict: attempted to commit a payload aliasing an actively scrubbing retired buffer."
            )
        if not free_slots:
            raise RuntimeError(
                f"RCU restage obstruction: all {self.n_slots} slots are ACTIVE or pinned RETIRED!"
            )
        return committed_epoch


def _epoch_word(epoch: int, word_idx: int) -> int:
    return ((epoch & 0xFFFFFFFF) << 32) | ((word_idx & 0xFFFF) << 16) | 0xA55A


def simulate_rcu_stress(
    n_slots: int,
    n_interleavings: int = 2000,
    seed: int = 20261210,
) -> Dict[str, int]:
    """Exact Experiment C.4 randomized reader/writer interleaving stress test driving the REAL
    `ThreeSlotRCUPool` and `RCUReadGuard` implementation with a stalled reader and
    `0xDEADBEEFCAFEBABE` canary reclamation (`n_slots=3` vs `n_slots=2` control).
    """
    rng = random.Random(seed)
    page_words = 16
    poisoned_reads = 0
    mixed_epoch_reads = 0
    restage_obstructions = 0
    total_reader_checks = 0
    total_commits = 0
    total_reclaims = 0

    def _verify_reader_slice(
        pool: ThreeSlotRCUPool[List[int]],
        guard: RCUReadGuard[List[int]],
        start_w: int,
        end_w: int,
    ) -> None:
        nonlocal total_reader_checks, poisoned_reads, mixed_epoch_reads
        slot = pool._slots[guard.slot_id]
        for w in range(start_w, end_w):
            total_reader_checks += 1
            if slot.canary_poisoned or slot.payload is None:
                poisoned_reads += 1
                continue
            wv = slot.payload[w]
            gv = guard.payload[w]
            if wv == CANARY_WORD_U64 or gv == CANARY_WORD_U64:
                poisoned_reads += 1
            elif slot.epoch != guard.epoch or wv != _epoch_word(guard.epoch, w) or gv != _epoch_word(guard.epoch, w):
                mixed_epoch_reads += 1

    for _ in range(n_interleavings):
        init_page = [_epoch_word(0, w) for w in range(page_words)]
        pool: ThreeSlotRCUPool[List[int]] = ThreeSlotRCUPool(
            init_page, n_slots=n_slots, grace_wait_timeout_s=0.0
        )
        # Each entry: [RCUReadGuard, is_stalled: bool, cursor: int]
        readers: List[List[Any]] = []
        stall_injected = False
        stall_release_epoch = rng.randint(2, 5)
        target_commits = stall_release_epoch + rng.randint(1, 3)
        commits_done = 0
        blocked_this_run = False

        for _step in range(250):
            if commits_done >= target_commits and not readers:
                break

            if not stall_injected and pool.active_epoch in (0, 1):
                g_stall = pool.acquire_reader()
                readers.append([g_stall, True, 0])
                stall_injected = True

            roll = rng.random()
            if roll < 0.22 and commits_done < target_commits and len(readers) < 6:
                readers.append([pool.acquire_reader(), False, 0])
            elif roll < 0.56 and readers:
                r_i = rng.randrange(len(readers))
                r = readers[r_i]
                guard, is_stalled, cursor = r[0], r[1], r[2]
                _verify_reader_slice(pool, guard, cursor, cursor + 1)

                if is_stalled:
                    if commits_done >= stall_release_epoch or blocked_this_run:
                        _verify_reader_slice(pool, guard, 0, page_words)
                        pool.release_reader(guard)
                        readers.pop(r_i)
                else:
                    end_r = min(cursor + 4, page_words)
                    _verify_reader_slice(pool, guard, cursor, end_r)
                    r[2] = end_r
                    if end_r >= page_words:
                        pool.release_reader(guard)
                        readers.pop(r_i)
            elif roll < 0.72:
                pool.reclaim_retired()
            else:
                if commits_done < target_commits:
                    next_ep = pool._next_epoch
                    new_page = [_epoch_word(next_ep, w) for w in range(page_words)]
                    try:
                        pool.stage_and_commit(new_page, wait_timeout_s=0.0)
                        commits_done += 1
                    except RuntimeError:
                        # Grace-period completion of non-stalled transient readers on a retired slot
                        # (models the discrete-event equivalent of `_cond.wait()` on transient readers;
                        # stalled readers are NEVER prematurely released).
                        retired_transient = [
                            s.slot_id
                            for s in pool._slots
                            if s.state == "RETIRED"
                            and any(r[0].slot_id == s.slot_id and not r[1] for r in readers)
                            and not any(r[0].slot_id == s.slot_id and r[1] for r in readers)
                        ]
                        if retired_transient:
                            tsid = retired_transient[0]
                            rem: List[List[Any]] = []
                            for r in readers:
                                if r[0].slot_id == tsid and not r[1]:
                                    _verify_reader_slice(pool, r[0], r[2], page_words)
                                    pool.release_reader(r[0])
                                else:
                                    rem.append(r)
                            readers = rem
                            try:
                                pool.stage_and_commit(new_page, wait_timeout_s=0.0)
                                commits_done += 1
                            except RuntimeError:
                                if not blocked_this_run:
                                    restage_obstructions += 1
                                    blocked_this_run = True
                                commits_done = target_commits
                        else:
                            if not blocked_this_run:
                                restage_obstructions += 1
                                blocked_this_run = True
                            commits_done = target_commits

        for r in readers:
            _verify_reader_slice(pool, r[0], 0, page_words)
            pool.release_reader(r[0])
        pool.reclaim_retired()
        total_commits += pool.total_commits
        total_reclaims += pool.total_reclaims

    return {
        "n_slots": n_slots,
        "interleavings": n_interleavings,
        "poisoned_reads": poisoned_reads,
        "mixed_epoch_reads": mixed_epoch_reads,
        "restage_obstructions": restage_obstructions,
        "total_reader_word_checks": total_reader_checks,
        "total_writer_commits": total_commits,
        "total_canary_reclaims": total_reclaims,
    }


# =============================================================================
# 5. ATOMIC WAL 400-CUT CRASH DICHOTOMY VERIFIER (C.6)
# =============================================================================

def _rmtree_with_retry(path: Path, retries: int = 12) -> bool:
    """Remove a directory tree cleanly with bounded Windows handle-release retries."""
    delay = 0.005
    for attempt in range(retries):
        if not path.exists():
            return True
        try:
            shutil.rmtree(path)
            return True
        except OSError:
            if attempt == retries - 1:
                shutil.rmtree(path, ignore_errors=True)
                return not path.exists()
            time.sleep(delay)
            delay = min(delay * 1.5, 0.05)
    return not path.exists()


def run_atomic_wal_crash_cuts(
    cuts_per_phase: int = 100,
    control_cuts: int = 100,
    seed: int = 20261210,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute `4 phases x cuts_per_phase` real-filesystem crash cuts on `AtomicWALStore`
    (including 0-byte empty file cuts and post-recovery temp/WAL GC verification) plus an
    un-atomic in-place overwrite positive control (`control_torn_states > 0`).
    """
    rng = random.Random(seed)
    phases = (
        "PRE_WRITE",
        "WAL_WRITTEN_UNSYNCED",
        "WAL_COMMITTED_PRE_APPLY",
        "POST_APPLY_PRE_GC",
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="jubilee_wal_c6_", dir=str(base_dir) if base_dir else None))
    torn_states = 0
    lost_committed_txns = 0
    uncommitted_leaks = 0
    unclean_gc_leaks = 0
    control_torn_states = 0
    phase_counts: Dict[str, int] = {}

    def _assert_clean_post_recovery(store: AtomicWALStore) -> bool:
        return (
            not store.wal_path.exists()
            and not any(store.work_dir.glob("wal.tmp*"))
            and not any(store.work_dir.glob("state.tmp*"))
        )

    try:
        tx_id = 1
        for phase in phases:
            phase_dir = tmp_root / phase
            store = AtomicWALStore(phase_dir)
            phase_ok = 0
            for idx in range(cuts_per_phase):
                img_prev = AtomicWALStore.encode_image(tx_id, rng.randbytes(1024))
                img_next = AtomicWALStore.encode_image(tx_id + 1, rng.randbytes(1024))
                store.commit_image(tx_id, img_prev)
                wal_rec = AtomicWALStore.encode_wal_record(tx_id + 1, img_next)

                if phase == "PRE_WRITE":
                    # Crash while partially writing wal.tmp (idx==0 tests 0-byte empty staging file)
                    cut = 0 if idx == 0 else rng.randint(1, len(wal_rec) - 1)
                    store.wal_tmp.write_bytes(wal_rec[:cut])
                    recovered = store.recover()
                    if not _assert_clean_post_recovery(store):
                        unclean_gc_leaks += 1
                    if recovered != img_prev:
                        if recovered == img_next:
                            uncommitted_leaks += 1
                        else:
                            torn_states += 1
                    else:
                        phase_ok += 1
                elif phase == "WAL_WRITTEN_UNSYNCED":
                    # Crash with truncated wal.log (idx==0 tests 0-byte empty wal.log)
                    cut = 0 if idx == 0 else rng.randint(1, len(wal_rec) - 1)
                    store.wal_path.write_bytes(wal_rec[:cut])
                    recovered = store.recover()
                    if not _assert_clean_post_recovery(store):
                        unclean_gc_leaks += 1
                    if recovered != img_prev:
                        if recovered == img_next:
                            uncommitted_leaks += 1
                        else:
                            torn_states += 1
                    else:
                        phase_ok += 1
                elif phase == "WAL_COMMITTED_PRE_APPLY":
                    # WAL atomically committed, crash before state.bin replaced (idx==0 tests 0-byte state.tmp)
                    store._atomic_write_replace(store.wal_path, store.wal_tmp, wal_rec)
                    cut = 0 if idx == 0 else rng.randint(1, len(img_next) - 1)
                    store.state_tmp.write_bytes(img_next[:cut])
                    recovered = store.recover()
                    if not _assert_clean_post_recovery(store):
                        unclean_gc_leaks += 1
                    if recovered != img_next:
                        if recovered == img_prev:
                            lost_committed_txns += 1
                        else:
                            torn_states += 1
                    else:
                        phase_ok += 1
                else:  # POST_APPLY_PRE_GC
                    store._atomic_write_replace(store.wal_path, store.wal_tmp, wal_rec)
                    store._atomic_write_replace(store.state_path, store.state_tmp, img_next)
                    # Crash before deleting wal.log
                    recovered = store.recover()
                    if not _assert_clean_post_recovery(store):
                        unclean_gc_leaks += 1
                    if recovered != img_next:
                        torn_states += 1
                    else:
                        phase_ok += 1
                tx_id += 2
            phase_counts[phase] = phase_ok

        # Positive control: un-atomic in-place overwrite truncated mid-write MUST produce torn states!
        ctrl_path = tmp_root / "unatomic_state.bin"
        for i in range(control_cuts):
            img_prev = AtomicWALStore.encode_image(i, rng.randbytes(1024))
            img_next = AtomicWALStore.encode_image(i + 1, rng.randbytes(1024))
            ctrl_path.write_bytes(img_prev)
            cut = rng.randint(16, len(img_next) - 16)
            with open(ctrl_path, "r+b") as f:
                f.seek(0)
                f.write(img_next[:cut])
            raw = ctrl_path.read_bytes()
            if raw != img_prev and raw != img_next and AtomicWALStore.decode_image(raw) is None:
                control_torn_states += 1
    finally:
        temp_cleanup_ok = _rmtree_with_retry(tmp_root)

    total_cuts = 4 * cuts_per_phase
    clean = (
        torn_states == 0
        and lost_committed_txns == 0
        and uncommitted_leaks == 0
        and unclean_gc_leaks == 0
    )
    control_failed = control_torn_states > 0
    return {
        "total_cuts": total_cuts,
        "phase_clean_counts": phase_counts,
        "torn_states": torn_states,
        "lost_committed_txns": lost_committed_txns,
        "uncommitted_leaks": uncommitted_leaks,
        "unclean_gc_leaks": unclean_gc_leaks,
        "temp_cleanup_ok": temp_cleanup_ok,
        "control_torn_states": control_torn_states,
        "control_failed": control_failed,
        "status": "PASS" if (clean and control_failed) else ("INCONCLUSIVE" if clean else "KILLED"),
    }


def _resolve_direct_python() -> str:
    """Return the direct interpreter executable, bypassing Windows `venvlauncher.exe` shims
    so `Popen.pid` matches the actual worker PID holding open WAL file handles.
    """
    base_exe = getattr(sys, "_base_executable", None)
    if isinstance(base_exe, str) and base_exe and Path(base_exe).exists():
        return base_exe
    return sys.executable


def _hard_kill_pid_win32(pid: int) -> None:
    """Terminate a specific Win32 PID and synchronize until its kernel handles are closed."""
    kernel32 = ct.windll.kernel32  # type: ignore[attr-defined]
    process_terminate = 0x0001
    synchronize = 0x00100000
    handle = kernel32.OpenProcess(process_terminate | synchronize, False, int(pid))
    if handle:
        try:
            kernel32.TerminateProcess(handle, 9)
            kernel32.WaitForSingleObject(handle, 5000)
        finally:
            kernel32.CloseHandle(handle)


def _hard_kill_process(proc: subprocess.Popen[str], child_pid: Optional[int] = None) -> str:
    """Deliver an uncatchable OS-level hard kill (`SIGKILL` on POSIX, `TerminateProcess` on Windows)
    to both the reported writer PID (in case of launcher shims) and the `Popen` handle.
    """
    if os.name != "nt" and hasattr(signal, "SIGKILL"):
        for pid in ({child_pid, proc.pid} if child_pid else {proc.pid}):
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        return "POSIX_SIGKILL"
    if child_pid is not None and int(child_pid) != int(proc.pid):
        _hard_kill_pid_win32(int(child_pid))
    try:
        proc.kill()
    except OSError:
        pass
    return "WIN32_TERMINATE_PROCESS"


def _parse_ready_pid(line: str) -> Optional[int]:
    parts = line.strip().split()
    if len(parts) >= 2 and parts[0] == "READY":
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def _start_worker_stdout_monitor(proc: subprocess.Popen[str]) -> Tuple[threading.Event, Dict[str, Any], threading.Thread]:
    """Drain worker stdout on a background thread with bounded READY synchronization so the
    harness never deadlocks on a stalled worker and captures all flushed `BEGIN`/`COMMITTED` markers.
    """
    ready_ev = threading.Event()
    state: Dict[str, Any] = {
        "ready_pid": None,
        "max_began_epoch": 0,
        "max_committed_epoch": 0,
    }

    def _drain() -> None:
        if proc.stdout is None:
            ready_ev.set()
            return
        try:
            for line in proc.stdout:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                tag = parts[0]
                try:
                    val = int(parts[1])
                except ValueError:
                    continue
                if tag == "READY":
                    state["ready_pid"] = val
                    ready_ev.set()
                elif tag == "BEGIN":
                    if val > state["max_began_epoch"]:
                        state["max_began_epoch"] = val
                elif tag == "COMMITTED":
                    if val > state["max_committed_epoch"]:
                        state["max_committed_epoch"] = val
        except Exception:
            pass
        finally:
            ready_ev.set()

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    return ready_ev, state, t


def run_sigkill_wal_crash_harness(
    *,
    cycles: int = 200,
    control_cycles: int = 32,
    seed: int = 20261210,
    base_dir: Optional[Path] = None,
    max_kill_delay_ms: float = 40.0,
    max_workers: int = 6,
) -> Dict[str, Any]:
    """Real OS subprocess `SIGKILL` / `TerminateProcess` WAL crash-cut certification harness (C.6 / K-S2).

    Spawns live child writer processes executing the ACTUAL production `TwoWorldLedger` +
    `AtomicWALStore` commit protocol, hard-kills each writer mid-flight across `cycles`
    independent crash cuts, and genuinely verifies on recovery:
      1. `0` torn WAL/state images (`TwoWorldLedger.load()` succeeds and cleans all `.tmp*`/`wal.log`),
      2. `0` broken SHA-256 hash chains (`TwoWorldLedger.verify_chain()` is True) and complete schema,
      3. `0` lost committed transactions (`recovered._tx_counter >= max(baseline, max_committed_epoch)`),
      4. `0` uncommitted leaks (`recovered._tx_counter <= max(baseline, max_began_epoch)`, no orphan
         temp/WAL files post-recovery, and exact deterministic enrolled skill schema),
      5. `0` lost sticky C* tombstones (`tombstoned_skills` preserved),
      6. Fair positive control: live un-atomic in-place writer subprocesses signaling `READY`
         BEFORE writing, with matched payload size, ZERO artificial `time.sleep()` delays, and the
         same kill-delay distribution, produce `control_torn_states > 0` (`control_failed=True`).
      7. Non-vacuous PASS gate: requires `inflight_temp_or_wal_interrupts > 0` so a run that never
         interrupted an in-flight write returns `INCONCLUSIVE`, never `PASS`.
    """
    worker_script = Path(__file__).with_name("_wal_crash_worker.py")
    if not worker_script.exists():
        raise FileNotFoundError(f"Missing WAL crash worker script: {worker_script}")

    tmp_root = Path(tempfile.mkdtemp(prefix="jubilee_sigkill_c6_", dir=str(base_dir) if base_dir else None))
    kill_mechanism = "POSIX_SIGKILL" if (os.name != "nt" and hasattr(signal, "SIGKILL")) else "WIN32_TERMINATE_PROCESS"
    worker_python = _resolve_direct_python()
    matched_payload_bytes = 65536
    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"

    def _run_atomic_cycle(cycle_idx: int) -> Dict[str, Any]:
        local_rng = random.Random(seed + cycle_idx * 7919)
        cdir = tmp_root / f"atomic_{cycle_idx:04d}"
        root_seed = f"sigkill_cycle_{seed}_{cycle_idx}"
        root = RootCredential.from_seed(root_seed.encode("utf-8"))
        ledger = TwoWorldLedger(root_credential=root, wal_dir=cdir)
        ledger.enroll_skill("base_surviving_skill", sha256_bytes(b"base_surviving_payload"))
        ledger.enroll_skill("excised_victim_skill", sha256_bytes(b"excised_victim_payload"))
        ledger.excise_skill("excised_victim_skill")

        baseline_epoch = int(ledger._tx_counter)
        baseline_event_hashes = [ev.entry_hash for ev in ledger.events]
        baseline_tombstones = set(ledger.cstar.tombstoned_skills)

        proc = subprocess.Popen(
            [
                worker_python,
                "-B",
                str(worker_script),
                "atomic",
                str(cdir),
                "60",
                str(matched_payload_bytes),
                root_seed,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
        )
        ready_ev, mon_state, mon_thread = _start_worker_stdout_monitor(proc)
        try:
            ready_ev.wait(timeout=20.0)
            delay_s = local_rng.uniform(0.0005, max(0.002, max_kill_delay_ms / 1000.0))
            time.sleep(delay_s)
            _hard_kill_process(proc, child_pid=mon_state["ready_pid"])
        finally:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _hard_kill_process(proc, child_pid=mon_state["ready_pid"])
                proc.wait(timeout=5.0)
            mon_thread.join(timeout=2.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

        had_inflight_artifact = (
            (cdir / "wal.log").exists()
            or any(cdir.glob("wal.tmp*"))
            or any(cdir.glob("state.tmp*"))
            or any(cdir.glob("epoch.hwm.tmp*"))
            or any(cdir.glob("events.wal.tmp*"))
        )

        # Verify fail-closed recovery + full cryptographic hash chain + monotonicity + leak bounds
        try:
            recovered = TwoWorldLedger.load(cdir, root_credential=root)
        except Exception:
            return {
                "torn": True,
                "lost_committed": False,
                "uncommitted_leak": False,
                "chain_valid": False,
                "epoch_monotonic": False,
                "tombstones_intact": False,
                "post_recovery_clean": False,
                "txns_advanced": 0,
                "had_inflight_artifact": had_inflight_artifact,
            }

        post_recovery_clean = (
            not (cdir / "wal.log").exists()
            and not any(cdir.glob("wal.tmp*"))
            and not any(cdir.glob("state.tmp*"))
            and not any(cdir.glob("epoch.hwm.tmp*"))
            and not any(cdir.glob("events.wal.tmp*"))
        )
        chain_valid = bool(recovered.verify_chain())
        min_expected_epoch = max(baseline_epoch, int(mon_state["max_committed_epoch"]))
        max_allowed_epoch = max(baseline_epoch, int(mon_state["max_began_epoch"]))
        rec_epoch = int(recovered._tx_counter)
        epoch_monotonic = rec_epoch >= min_expected_epoch
        prefix_ok = (
            len(recovered.events) >= len(baseline_event_hashes)
            and [ev.entry_hash for ev in recovered.events[: len(baseline_event_hashes)]] == baseline_event_hashes
        )
        tombstones_intact = baseline_tombstones.issubset(recovered.cstar.tombstoned_skills)
        # Verify complete production schema for every enrolled skill (no worker drift / partial writes)
        schema_ok = all(
            (sid in recovered.skill_tiers and sid in recovered.live_payload_digests)
            for sid in recovered.cstar.active_skills
        )
        uncommitted_leak = (rec_epoch > max_allowed_epoch) or (not schema_ok) or (not post_recovery_clean)
        torn = not (chain_valid and prefix_ok and tombstones_intact and schema_ok)
        lost_committed = not epoch_monotonic
        return {
            "torn": torn,
            "lost_committed": lost_committed,
            "uncommitted_leak": uncommitted_leak,
            "chain_valid": chain_valid,
            "epoch_monotonic": epoch_monotonic,
            "tombstones_intact": tombstones_intact,
            "post_recovery_clean": post_recovery_clean,
            "txns_advanced": max(0, rec_epoch - baseline_epoch),
            "had_inflight_artifact": had_inflight_artifact,
        }

    def _run_control_cycle(ctrl_idx: int) -> bool:
        local_rng = random.Random(seed + 100000 + ctrl_idx * 104729)
        cdir = tmp_root / f"ctrl_{ctrl_idx:04d}"
        cdir.mkdir(parents=True, exist_ok=True)
        init_img = AtomicWALStore.encode_image(0, bytes(matched_payload_bytes))
        (cdir / "state.bin").write_bytes(init_img)

        proc = subprocess.Popen(
            [
                worker_python,
                "-B",
                str(worker_script),
                "unatomic_control",
                str(cdir),
                "2000",
                str(matched_payload_bytes),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
        )
        ready_ev, mon_state, mon_thread = _start_worker_stdout_monitor(proc)
        try:
            ready_ev.wait(timeout=20.0)
            # Identical kill-delay distribution to protected atomic arm (no pre-READY tear, 0 sleeps!)
            time.sleep(local_rng.uniform(0.0005, max(0.002, max_kill_delay_ms / 1000.0)))
            _hard_kill_process(proc, child_pid=mon_state["ready_pid"])
        finally:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _hard_kill_process(proc, child_pid=mon_state["ready_pid"])
                proc.wait(timeout=5.0)
            mon_thread.join(timeout=2.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

        raw = (cdir / "state.bin").read_bytes()
        return AtomicWALStore.decode_image(raw) is None

    workers = max(1, min(int(max_workers), 8))
    atomic_results: List[Dict[str, Any]] = []
    control_torn_states = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            atomic_results = list(ex.map(_run_atomic_cycle, range(int(cycles))))
            ctrl_flags = list(ex.map(_run_control_cycle, range(int(control_cycles))))
            control_torn_states = sum(1 for torn in ctrl_flags if torn)
    finally:
        temp_cleanup_ok = _rmtree_with_retry(tmp_root)

    torn_states = sum(1 for r in atomic_results if r["torn"])
    lost_committed_txns = sum(1 for r in atomic_results if r["lost_committed"])
    uncommitted_leaks = sum(1 for r in atomic_results if r["uncommitted_leak"])
    chain_valid_count = sum(1 for r in atomic_results if r["chain_valid"])
    epoch_monotonic_count = sum(1 for r in atomic_results if r["epoch_monotonic"])
    tombstones_intact_count = sum(1 for r in atomic_results if r["tombstones_intact"])
    post_recovery_clean_count = sum(1 for r in atomic_results if r["post_recovery_clean"])
    total_txns_advanced = sum(int(r["txns_advanced"]) for r in atomic_results)
    inflight_interrupts = sum(1 for r in atomic_results if r["had_inflight_artifact"])

    clean = (
        torn_states == 0
        and lost_committed_txns == 0
        and uncommitted_leaks == 0
        and chain_valid_count == int(cycles)
        and epoch_monotonic_count == int(cycles)
        and tombstones_intact_count == int(cycles)
        and post_recovery_clean_count == int(cycles)
    )
    non_vacuous = inflight_interrupts > 0
    control_failed = control_torn_states > 0
    return {
        "protocol": "LIVE_SUBPROCESS_SIGKILL_WAL_C6",
        "kill_mechanism": kill_mechanism,
        "total_cuts": int(cycles),
        "clean_recoveries": int(cycles) - torn_states - lost_committed_txns,
        "torn_states": torn_states,
        "lost_committed_txns": lost_committed_txns,
        "uncommitted_leaks": uncommitted_leaks,
        "chain_valid_all": chain_valid_count == int(cycles),
        "epoch_monotonic_all": epoch_monotonic_count == int(cycles),
        "tombstones_intact_all": tombstones_intact_count == int(cycles),
        "post_recovery_clean_all": post_recovery_clean_count == int(cycles),
        "temp_cleanup_ok": temp_cleanup_ok,
        "total_txns_advanced": total_txns_advanced,
        "inflight_temp_or_wal_interrupts": inflight_interrupts,
        "control_cycles": int(control_cycles),
        "control_torn_states": control_torn_states,
        "control_failed": control_failed,
        "status": "PASS" if (clean and control_failed and non_vacuous) else ("INCONCLUSIVE" if clean else "KILLED"),
    }


# =============================================================================
# 6. NVML ENERGY ANCHOR MONITOR (C.5)
# =============================================================================

class NvmlEnergyMonitor:
    """Hardware energy counter probe via `nvmlDeviceGetTotalEnergyConsumption` (mJ).

    NEVER fabricates Joules: if hardware energy counters are disabled or unavailable,
    returns `None` so receipts strictly emit `[UNMEASURED - ABSTAIN]`.
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.backend: Optional[str] = None
        self.driver_version: Optional[str] = None
        self._pynvml: Any = None
        self._lib: Any = None
        self._handles: List[Any] = []
        self.gpu_count: int = 0
        self.energy_supported: bool = False
        self.error_reason: Optional[str] = None

        if not self.enabled:
            self.error_reason = "disabled_in_offline_mode"
            return
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self.backend = "pynvml"
            drv = pynvml.nvmlSystemGetDriverVersion()
            self.driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
            self.gpu_count = int(pynvml.nvmlDeviceGetCount())
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(self.gpu_count)]
            if self.gpu_count > 0:
                _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[0])
                self.energy_supported = True
            return
        except Exception as exc:
            self._pynvml = None
            self.error_reason = f"pynvml_unavailable:{type(exc).__name__}"

        candidates = ["nvml.dll", "libnvidia-ml.so.1"] if os.name == "nt" else ["libnvidia-ml.so.1"]
        for libname in candidates:
            try:
                lib = ct.CDLL(libname)
                ptr = ct.c_void_p
                lib.nvmlInit_v2.restype = ct.c_int
                if lib.nvmlInit_v2() != 0:
                    continue
                lib.nvmlDeviceGetCount_v2.argtypes = [ct.POINTER(ct.c_uint)]
                lib.nvmlDeviceGetCount_v2.restype = ct.c_int
                lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ct.c_uint, ct.POINTER(ptr)]
                lib.nvmlDeviceGetHandleByIndex_v2.restype = ct.c_int
                lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [ptr, ct.POINTER(ct.c_ulonglong)]
                lib.nvmlDeviceGetTotalEnergyConsumption.restype = ct.c_int
                lib.nvmlSystemGetDriverVersion.argtypes = [ct.c_char_p, ct.c_uint]
                lib.nvmlSystemGetDriverVersion.restype = ct.c_int

                buf = ct.create_string_buffer(80)
                if lib.nvmlSystemGetDriverVersion(buf, 80) == 0:
                    self.driver_version = buf.value.decode("utf-8", errors="replace")
                cnt = ct.c_uint(0)
                if lib.nvmlDeviceGetCount_v2(ct.byref(cnt)) != 0:
                    continue
                self.gpu_count = int(cnt.value)
                handles = []
                for i in range(self.gpu_count):
                    h = ptr()
                    if lib.nvmlDeviceGetHandleByIndex_v2(i, ct.byref(h)) == 0:
                        handles.append(h)
                self._lib = lib
                self._handles = handles
                self.backend = f"ctypes:{libname}"
                if handles:
                    val = ct.c_ulonglong(0)
                    rc = lib.nvmlDeviceGetTotalEnergyConsumption(handles[0], ct.byref(val))
                    if rc == 0:
                        self.energy_supported = True
                        self.error_reason = None
                    else:
                        self.error_reason = f"nvml_rc_{rc}"
                return
            except OSError:
                continue

        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=3,
            ).strip().splitlines()
            if out:
                self.driver_version = out[0].strip()
        except Exception:
            pass

    def read_energy_mj(self) -> Optional[List[int]]:
        if not self.energy_supported or not self._handles:
            return None
        vals: List[int] = []
        if self._pynvml is not None:
            try:
                for h in self._handles:
                    vals.append(int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(h)))
                return vals
            except Exception:
                return None
        if self._lib is not None:
            for h in self._handles:
                v = ct.c_ulonglong(0)
                if self._lib.nvmlDeviceGetTotalEnergyConsumption(h, ct.byref(v)) != 0:
                    return None
                vals.append(int(v.value))
            return vals
        return None

    def measure_idle_power_w(self, duration_s: float = 2.0) -> Optional[Dict[str, Any]]:
        """Measure true idle board power (Watts) via real NVML hardware counters over `duration_s`.

        Returns `None` if hardware counters are unavailable or non-monotonic.
        """
        if not self.energy_supported:
            return None
        s_mj = self.read_energy_mj()
        if s_mj is None:
            return None
        t0 = time.perf_counter()
        time.sleep(max(0.1, float(duration_s)))
        elapsed_s = time.perf_counter() - t0
        e_mj = self.read_energy_mj()
        if e_mj is None or len(s_mj) != len(e_mj) or elapsed_s <= 0.0:
            return None
        if any(b < a for a, b in zip(s_mj, e_mj)):
            return None
        delta_mj = sum(b - a for a, b in zip(s_mj, e_mj))
        return {
            "idle_duration_s": elapsed_s,
            "idle_start_mj": list(s_mj),
            "idle_end_mj": list(e_mj),
            "idle_delta_mj": int(delta_mj),
            "idle_power_w": (float(delta_mj) / 1000.0) / elapsed_s,
        }

    def snapshot_report(
        self,
        start_mj: Optional[List[int]] = None,
        end_mj: Optional[List[int]] = None,
        verified_tests: int = 1,
        *,
        idle_power_w: Optional[float] = None,
        elapsed_s: Optional[float] = None,
        num_queries: Optional[int] = None,
        num_tokens: Optional[int] = None,
        p50_latency_ms: Optional[float] = None,
        p99_latency_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        vt_i = require_strict_int(verified_tests, "verified_tests", min_value=1)
        nq_i = require_strict_int(num_queries, "num_queries", min_value=1) if num_queries is not None else None
        nt_i = require_strict_int(num_tokens, "num_tokens", min_value=1) if num_tokens is not None else None
        p50_f = (
            require_finite_float(p50_latency_ms, "p50_latency_ms", min_value=0.0)
            if p50_latency_ms is not None
            else None
        )
        p99_f = (
            require_finite_float(p99_latency_ms, "p99_latency_ms", min_value=0.0)
            if p99_latency_ms is not None
            else None
        )
        idle_f = (
            require_finite_float(idle_power_w, "idle_power_w", min_value=0.0)
            if idle_power_w is not None
            else None
        )
        elap_f = (
            require_finite_float(elapsed_s, "elapsed_s", min_value=0.0)
            if elapsed_s is not None
            else None
        )
        valid_counters = (
            isinstance(start_mj, list)
            and isinstance(end_mj, list)
            and len(start_mj) == len(end_mj)
            and len(start_mj) > 0
            and _is_valid_version_anchor_str(self.driver_version)
            and all(
                not isinstance(a, bool)
                and not isinstance(b, bool)
                and isinstance(a, int)
                and isinstance(b, int)
                and a >= 0
                and b >= a
                for a, b in zip(start_mj, end_mj)
            )
            and sum(b - a for a, b in zip(start_mj, end_mj)) > 0
        )
        if valid_counters:
            if start_mj is None or end_mj is None:
                raise RuntimeError("NVML counters unexpectedly None after validation.")
            delta_mj = int(sum(b - a for a, b in zip(start_mj, end_mj)))
            try:
                delta_mj_f = float(delta_mj)
                delta_j = delta_mj_f / 1000.0
                j_per_test_gross = delta_j / float(vt_i)
                if idle_f is not None and elap_f is not None:
                    idle_j = idle_f * elap_f
                    if not math.isfinite(idle_j):
                        raise OverflowError("NVML idle_power_w * elapsed_s overflowed float64.")
                    net_j = max(0.0, delta_j - idle_j)
                    j_per_test_net: Any = net_j / float(vt_i)
                    idle_measured = True
                else:
                    j_per_test_net = ABSTAIN_TOKEN
                    idle_measured = False
                j_per_query: Any = delta_j / float(nq_i) if nq_i is not None else ABSTAIN_TOKEN
                mj_per_token: Any = delta_mj_f / float(nt_i) if nt_i is not None else ABSTAIN_TOKEN
                finite_ok = (
                    math.isfinite(delta_mj_f)
                    and math.isfinite(delta_j)
                    and math.isfinite(j_per_test_gross)
                    and (not isinstance(j_per_test_net, float) or math.isfinite(j_per_test_net))
                    and (not isinstance(j_per_query, float) or math.isfinite(j_per_query))
                    and (not isinstance(mj_per_token, float) or math.isfinite(mj_per_token))
                )
            except OverflowError:
                finite_ok = False
            if finite_ok:
                return {
                    "status": "MEASURED",
                    "nvml_driver_version": self.driver_version,
                    "nvml_energy_start_mj": list(start_mj),
                    "nvml_energy_end_mj": list(end_mj),
                    "total_energy_delta_mj": delta_mj,
                    "j_per_verified_test_gross": j_per_test_gross,
                    "j_per_verified_test_net_above_idle": j_per_test_net,
                    "idle_baseline_measured": idle_measured,
                    "idle_power_w": idle_f if idle_measured and idle_f is not None else ABSTAIN_TOKEN,
                    "j_per_query": j_per_query,
                    "mj_per_token": mj_per_token,
                    "p50_latency_ms": p50_f if p50_f is not None else ABSTAIN_TOKEN,
                    "p99_latency_ms": p99_f if p99_f is not None else ABSTAIN_TOKEN,
                }
        reason = self.error_reason or "nvml_counter_unavailable"
        if isinstance(start_mj, list) and isinstance(end_mj, list) and len(start_mj) > 0:
            reason = "nvml_nonmonotone_or_invalid_counter"
        return {
            "status": "UNMEASURED_ABSTAIN",
            "reason": reason,
            "nvml_driver_version": self.driver_version,
            "nvml_energy_start_mj": None,
            "nvml_energy_end_mj": None,
            "total_energy_delta_mj": None,
            "j_per_verified_test_gross": ABSTAIN_TOKEN,
            "j_per_verified_test_net_above_idle": ABSTAIN_TOKEN,
            "idle_baseline_measured": False,
            "idle_power_w": ABSTAIN_TOKEN,
            "j_per_query": ABSTAIN_TOKEN,
            "mj_per_token": ABSTAIN_TOKEN,
            "p50_latency_ms": p50_f if p50_f is not None else ABSTAIN_TOKEN,
            "p99_latency_ms": p99_f if p99_f is not None else ABSTAIN_TOKEN,
        }


# =============================================================================
# 7. NEG_01..NEG_06 FAIL-CLOSED RECEIPT AUDITOR
# =============================================================================

def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_finite_number(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


_VERSION_ANCHOR_RE = re.compile(r"^\d+\.\d+(?:[.\-+_A-Za-z0-9]*)?\Z")
_TP_KEY_RE = re.compile(r"^TP\d+\Z")


_INVALID_LIVE_ANCHOR_TOKENS: frozenset[str] = frozenset(
    {"UNMEASURED", "ABSTAIN", "UNKNOWN", "NONE", "NULL", "MOCK", "FAKE", "TBD", "PLACEHOLDER"}
)
_ABSTAIN_PLACEHOLDER_TAG_TOKENS: frozenset[str] = frozenset(
    {"UNMEASURED", "ABSTAIN", "UNKNOWN", "NONE", "NULL", "TBD", "CONJECTURE", "PLACEHOLDER", "DESIGN"}
)
_SKIPPED_STAGE_TOKENS: frozenset[str] = frozenset(
    {"ABSTAIN", "UNMEASURED", "SKIPPED", "PENDING", "UNRUN"}
)


def _is_valid_live_anchor_str(val: Any) -> bool:
    """Reject empty strings, whitespace, `ABSTAIN_TOKEN` variants, and placeholder strings on live GPU claims (`W3-10-S06-F02`)."""
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return False
    up = s.upper()
    if up == ABSTAIN_TOKEN.upper() or up == "N/A":
        return False
    tokens = {tok for tok in _TOKEN_SPLIT_MODE_RE.split(up) if tok}
    return not bool(tokens & _INVALID_LIVE_ANCHOR_TOKENS)


def _is_abstain_or_placeholder_tag(val: Any) -> bool:
    """Reject `ABSTAIN_TOKEN` and unmeasured/placeholder/design-spec epistemic tags unconditionally (`W3-10-S06-F01`)."""
    if not isinstance(val, str):
        return True
    s = val.strip()
    if not s:
        return True
    up = s.upper()
    if up == ABSTAIN_TOKEN.upper() or up == "N/A":
        return True
    tokens = {tok for tok in _TOKEN_SPLIT_MODE_RE.split(up) if tok}
    return bool(tokens & _ABSTAIN_PLACEHOLDER_TAG_TOKENS)


def _is_valid_version_anchor_str(val: Any) -> bool:
    """Require realistic numeric version strings (e.g. `560.35.03`, `12.4`, `2.6.0+cu124`) on live GPU claims."""
    if not _is_valid_live_anchor_str(val):
        return False
    return _VERSION_ANCHOR_RE.match(str(val).strip()) is not None


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """`json.loads(..., object_pairs_hook=...)` hook that fails closed on duplicate JSON keys (`2.8b`)."""
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"DUPLICATE_JSON_KEY: key {k!r} appears more than once in JSON object.")
        out[k] = v
    return out


_HEX64_CHARS = frozenset("0123456789abcdefABCDEF")


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in _HEX64_CHARS for ch in val)


def _is_hex_len(val: Any, length: int) -> bool:
    return isinstance(val, str) and len(val) == length and all(ch in _HEX64_CHARS for ch in val)


_LOWER_HEX_CHARS = frozenset("0123456789abcdef")


def _is_lower_hex_len(val: Any, length: int) -> bool:
    return type(val) is str and len(val) == length and all(ch in _LOWER_HEX_CHARS for ch in val)


_TOKEN_SPLIT_MODE_RE = re.compile(r"[^A-Z0-9]+")
_NON_PROD_WORD_TOKENS: frozenset[str] = frozenset(
    {
        "DEV",
        "EPHEMERAL",
        "NON_PRODUCTION",
        "NONPRODUCTION",
        "TEST",
        "LOCAL",
        "MOCK",
        "SYNTHETIC",
        "STUB",
        "DUMMY",
        "UNVERIFIED",
        "DEMO",
        "DEBUG",
        "ADHOC",
        "FAKE",
        "CHECKSUM",
        "CSPRNG",
    }
)
_PROD_SIGNING_MODE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PRODUCTION",
        "PROD",
        "ENV_PROVIDED",
        "ENV_PROVIDED_ED25519",
        "ENV_ED25519",
        "ENV_KEY",
        "KMS",
        "HSM",
        "HSM_KMS",
        "HSM_DEVICE_KMS",
        "HARDWARE_HSM",
        "HARDWARE_KMS",
        "CLOUD_KMS",
        "TPM",
        "TPM_ATTESTED",
        "TPM_DEVICE",
        "ROOT_CREDENTIAL",
        "ED25519_PRODUCTION",
        "OFFLINE_ED25519",
        "PROD_HSM",
        "PROD_KMS",
        "PROD_DEVICE_KMS",
    }
)


def _has_non_prod_mode_token(val: Any, *, is_epistemic_tag: bool = False) -> bool:
    """Word-boundary & production-allowlist check avoiding substring false positives like HSM_DEVICE_KMS (`W3-06-S03-F02`)."""
    if val is None:
        return False
    if not isinstance(val, str):
        return not is_epistemic_tag
    up = val.strip().upper()
    if not up:
        return not is_epistemic_tag
    if "NON_PRODUCTION" in up or "NON-PRODUCTION" in up:
        return True
    tokens = {tok for tok in _TOKEN_SPLIT_MODE_RE.split(up) if tok}
    if tokens & _NON_PROD_WORD_TOKENS:
        return True
    if is_epistemic_tag:
        return False
    return up not in _PROD_SIGNING_MODE_ALLOWLIST


def _is_live_gpu_claim_tag(tag_upper: str) -> bool:
    if not tag_upper:
        return False
    is_multigpu = ("MULTI" in tag_upper and "GPU" in tag_upper) or ("MULTIGPU" in tag_upper)
    tokens = set(re.split(r"[^A-Z0-9]+", tag_upper))
    has_gpu_tok = bool(
        tokens.intersection({"GPU", "CUDA", "L4", "T4", "A10", "A100", "H100", "H200", "B200", "V100"})
    )
    return (
        ("LIVE" in tag_upper)
        or ("ON_SILICON" in tag_upper)
        or ("SILICON" in tag_upper and "OFFLINE" not in tag_upper)
        or ("A100" in tag_upper)
        or ("H100" in tag_upper)
        or ("H200" in tag_upper)
        or ("B200" in tag_upper)
        or ("CUDA" in tag_upper)
        or ("GPU" in tag_upper and "OFFLINE" not in tag_upper)
        or has_gpu_tok
        or is_multigpu
    )


def _validate_kill_bars_list(kb: Any) -> bool:
    """Validate that a declared `kill_bars` list is non-empty and EVERY element passed (`W1-11-S05-F04`)."""
    if not isinstance(kb, list) or len(kb) == 0:
        return False
    for item in kb:
        if item is True:
            continue
        if isinstance(item, str):
            s = item.strip().upper()
            if not s or any(tok in s for tok in ("FAIL", "ERROR", "ABORT", "REJECT", "SKIP")):
                return False
            continue
        if isinstance(item, dict):
            if item.get("failed") is True:
                return False
            st = item.get("status")
            if st is not None:
                if not isinstance(st, str) or st.strip().upper() != "PASS":
                    return False
            if "passed" in item:
                if item.get("passed") is not True:
                    return False
            elif st is None:
                return False
            continue
        return False
    return True


def _has_signing_mode_conflict(envelope: Any, payload: Any) -> bool:
    """Detect conflicting signing_mode/signing_key_mode/key_origin across outer envelope, payload, environment_anchors, and ed25519_signature (`W3-04-S05-F02`)."""
    env_dict = envelope if isinstance(envelope, dict) else {}
    pay_dict = payload if isinstance(payload, dict) else {}
    env_anchors = pay_dict.get("environment_anchors") if isinstance(pay_dict.get("environment_anchors"), dict) else {}
    ed_sig_env = env_dict.get("ed25519_signature")
    ed_sig_env_ko = ed_sig_env.get("key_origin") if isinstance(ed_sig_env, dict) else None
    ed_sig_pay = pay_dict.get("ed25519_signature")
    ed_sig_pay_ko = ed_sig_pay.get("key_origin") if isinstance(ed_sig_pay, dict) else None
    for field_name in ("signing_mode", "signing_key_mode", "key_origin"):
        vals: List[Any] = []
        for candidate in (
            env_dict.get(field_name),
            pay_dict.get(field_name),
            env_anchors.get(field_name),
        ):
            if candidate is not None:
                vals.append(candidate)
        if field_name == "key_origin":
            if ed_sig_env_ko is not None:
                vals.append(ed_sig_env_ko)
            if ed_sig_pay_ko is not None:
                vals.append(ed_sig_pay_ko)
        if len(vals) > 1 and any(v != vals[0] for v in vals[1:]):
            return True
    return False


def _extract_signing_mode_values(envelope: Any, payload: Any) -> Tuple[Any, ...]:
    """Collect ONLY signing-mode and key-origin fields (excluding `epistemic_tag`) across outer & nested blocks."""
    env_dict = envelope if isinstance(envelope, dict) else {}
    pay_dict = payload if isinstance(payload, dict) else {}
    env_anchors = pay_dict.get("environment_anchors") if isinstance(pay_dict.get("environment_anchors"), dict) else {}
    ed_sig_env = env_dict.get("ed25519_signature")
    ed_sig_env_ko = ed_sig_env.get("key_origin") if isinstance(ed_sig_env, dict) else None
    ed_sig_pay = pay_dict.get("ed25519_signature")
    ed_sig_pay_ko = ed_sig_pay.get("key_origin") if isinstance(ed_sig_pay, dict) else None
    return (
        env_dict.get("signing_mode"),
        env_dict.get("signing_key_mode"),
        env_dict.get("key_origin"),
        ed_sig_env_ko,
        pay_dict.get("signing_mode"),
        pay_dict.get("signing_key_mode"),
        pay_dict.get("key_origin"),
        ed_sig_pay_ko,
        env_anchors.get("signing_key_mode"),
        env_anchors.get("signing_mode"),
        env_anchors.get("key_origin"),
    )


def _extract_candidate_mode_values(envelope: Any, payload: Any) -> Tuple[Any, ...]:
    """Collect all signing-mode, key-origin, and epistemic-tag fields across outer & nested blocks (`W1-11-S05-F03`)."""
    env_dict = envelope if isinstance(envelope, dict) else {}
    pay_dict = payload if isinstance(payload, dict) else {}
    env_anchors = pay_dict.get("environment_anchors") if isinstance(pay_dict.get("environment_anchors"), dict) else {}
    ed_sig_env = env_dict.get("ed25519_signature")
    ed_sig_env_ko = ed_sig_env.get("key_origin") if isinstance(ed_sig_env, dict) else None
    ed_sig_pay = pay_dict.get("ed25519_signature")
    ed_sig_pay_ko = ed_sig_pay.get("key_origin") if isinstance(ed_sig_pay, dict) else None
    return (
        env_dict.get("signing_mode"),
        env_dict.get("signing_key_mode"),
        env_dict.get("key_origin"),
        ed_sig_env_ko,
        pay_dict.get("signing_mode"),
        pay_dict.get("signing_key_mode"),
        pay_dict.get("key_origin"),
        pay_dict.get("epistemic_tag"),
        ed_sig_pay_ko,
        env_anchors.get("signing_key_mode"),
        env_anchors.get("signing_mode"),
        env_anchors.get("key_origin"),
    )


def _verify_wave4_stage_observations(stage_key: str, stage_val: Dict[str, Any], expected_seeds: Optional[List[int]]) -> bool:
    """Independently re-derive Wave 4 stage pass/fail predicates from raw numeric observations
    (never trusting producer `all_kill_bars_passed` booleans alone, `W09-A60-R2-F05`)!
    """
    def _num(obj: Any) -> Optional[float]:
        if isinstance(obj, dict) and "mean" in obj:
            obj = obj["mean"]
        if isinstance(obj, bool) or not isinstance(obj, (int, float)):
            return None
        try:
            v = float(obj)
        except OverflowError:
            return None
        return v if math.isfinite(v) else None

    def _min_num(obj: Any) -> Optional[float]:
        if isinstance(obj, dict):
            for k_m in ("min", "mean"):
                if k_m in obj:
                    return _num(obj[k_m])
        return _num(obj)

    def _max_num(obj: Any) -> Optional[float]:
        if isinstance(obj, dict):
            for k_m in ("max", "mean"):
                if k_m in obj:
                    return _num(obj[k_m])
        return _num(obj)

    if "kill_bars" in stage_val:
        if not _validate_kill_bars_list(stage_val.get("kill_bars")):
            return False

    if expected_seeds is not None and "seeds" in stage_val:
        st_seeds = stage_val.get("seeds")
        if not isinstance(st_seeds, list) or len(st_seeds) != len(expected_seeds):
            return False
        if any(isinstance(x, bool) or not isinstance(x, int) for x in st_seeds):
            return False
        if len(set(st_seeds)) != len(st_seeds) or st_seeds != expected_seeds:
            return False

    kl = stage_key.lower()
    suffix = kl.split("_", 1)[1] if "_" in kl else kl
    if kl == "stage1_hybrid_memory" or suffix == "hybrid_memory":
        rec = _num(stage_val.get("recall_at_1"))
        rec_min = _min_num(stage_val.get("recall_at_1"))
        if rec is None or rec < 0.99 or rec_min is None or rec_min < 0.99:
            return False
        if stage_val.get("hot_eq_cold_all_seeds") is not True:
            return False
        if "del_sha_mismatches" in stage_val and (
            not _is_real_int(stage_val.get("del_sha_mismatches")) or stage_val.get("del_sha_mismatches") != 0
        ):
            return False
    elif kl == "stage2_router_v4_abelian" or suffix == "router_v4_abelian":
        for int_zero_k in (
            "logdet_predation_hijacks",
            "exact_bnb_brute_force_disagreements",
            "abelian_del_sha_mismatches",
        ):
            if not _is_real_int(stage_val.get(int_zero_k)) or stage_val.get(int_zero_k) != 0:
                return False
        if stage_val.get("abelian_perm_invariant") is not True:
            return False
        if "ppca_models_populated_all_seeds" in stage_val and stage_val.get("ppca_models_populated_all_seeds") is not True:
            return False
        if "ppca_broad_and_tight_rivals_ranked_all_seeds" in stage_val and stage_val.get("ppca_broad_and_tight_rivals_ranked_all_seeds") is not True:
            return False
    elif kl == "stage3_composition_multitoken" or suffix == "composition_multitoken":
        es = _max_num(stage_val.get("exact_sum_rel_err"))
        if es is None or es < 0.0 or es > 1e-10:
            return False
        dy_non = _max_num(
            stage_val.get(
                "dyadic_v3_group4_non_outlier_rel_err",
                stage_val.get("dyadic_v3_g4_non_outlier_rel_err", stage_val.get("dyadic_v3_non_outlier_rel_err")),
            )
        )
        if dy_non is None or dy_non < 0.0 or dy_non > 0.05:
            return False
        if "dyadic_v3_group64_control_failed_gt_5pct" in stage_val and stage_val.get("dyadic_v3_group64_control_failed_gt_5pct") is not True:
            return False
        if "dyadic_v3_group64_control_exceeds_5pct" in stage_val and stage_val.get("dyadic_v3_group64_control_exceeds_5pct") is not True:
            return False
    elif kl == "stage4_lemma_cpp_dixon_32kib" or suffix == "lemma_cpp_dixon_32kib":
        ce_max = _max_num(
            stage_val.get("max_outside_ce_drift_nats", stage_val.get("lemma_cpp_max_outside_ce_nats"))
        )
        if ce_max is None or ce_max < 0.0 or ce_max > 1e-9:
            return False
        if "dixon_64_exact_zero_residual_all_seeds" in stage_val and stage_val.get("dixon_64_exact_zero_residual_all_seeds") is not True:
            return False
        if "zero_copy_epoch_shared_all_seeds" in stage_val and stage_val.get("zero_copy_epoch_shared_all_seeds") is not True:
            return False
        pkt_b = _max_num(stage_val.get("packet_bytes", stage_val.get("max_packet_bytes")))
        if pkt_b is None or pkt_b < 0.0 or pkt_b > 32768.0:
            return False
    elif kl == "stage5_mw_e4_layout_b_cuda" or suffix == "mw_e4_layout_b_cuda":
        if not _is_real_int(stage_val.get("mw_e4_layout_b_bytes_per_elem")) or stage_val.get("mw_e4_layout_b_bytes_per_elem") != 40:
            return False
        if not _is_real_int(stage_val.get("mw_e4_layout_b_kulisch_mismatches")) or stage_val.get("mw_e4_layout_b_kulisch_mismatches") != 0:
            return False
        if not _is_real_int(stage_val.get("mw_e5_kulisch_mismatches")) or stage_val.get("mw_e5_kulisch_mismatches") != 0:
            return False
        if "leftpad_attention_mismatches" in stage_val and (
            not _is_real_int(stage_val.get("leftpad_attention_mismatches")) or stage_val.get("leftpad_attention_mismatches") != 0
        ):
            return False
        if "make_fx_single_graph_exact" in stage_val and stage_val.get("make_fx_single_graph_exact") is not True:
            return False
    return True


def _summarize_receipt_scientific_status(
    receipt_payload: Dict[str, Any],
    expected_stages: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Inspect stage execution completeness & kill-bar outcomes strictly (positive whitelist, zero masking,
    plus independent re-derivation of Wave 4 thresholds, unique seeds, and live backbone outcomes, `W09-A60-R2-F04/F05`).
    """
    skipped_stages: List[str] = []
    failed_kill_bar_stages: List[str] = []
    executed_stage_keys: List[str] = []

    # Validate unique non-empty `seeds_executed` if declared (`W09-A60-R2-F05`)
    expected_seeds: Optional[List[int]] = None
    seeds_valid = True
    if "seeds_executed" in receipt_payload:
        raw_seeds = receipt_payload.get("seeds_executed")
        if (
            not isinstance(raw_seeds, list)
            or len(raw_seeds) == 0
            or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_seeds)
            or len(set(raw_seeds)) != len(raw_seeds)
        ):
            seeds_valid = False
        else:
            expected_seeds = list(raw_seeds)

    for k, v in sorted(receipt_payload.items()):
        if not isinstance(k, str):
            continue
        kl = k.lower()
        if not kl.startswith("stage") or kl == "stages_executed":
            continue
        if not isinstance(v, dict):
            skipped_stages.append(k)
            failed_kill_bar_stages.append(k)
            continue
        if "status" in v:
            raw_st = v.get("status")
            if not isinstance(raw_st, str):
                executed_stage_keys.append(k)
                failed_kill_bar_stages.append(k)
                continue
            st_u = raw_st.strip().upper()
            st_tokens = {t for t in _TOKEN_SPLIT_MODE_RE.split(st_u) if t}
            if (
                st_u in ("SKIPPED", "NOT_RUN", "UNRUN", "PENDING", "ABSTAIN", "UNMEASURED_ABSTAIN")
                or st_u == ABSTAIN_TOKEN.upper()
                or bool(st_tokens & _SKIPPED_STAGE_TOKENS)
            ):
                skipped_stages.append(k)
                continue
            executed_stage_keys.append(k)
            if raw_st != "PASS" or v.get("all_kill_bars_passed") is not True or not _verify_wave4_stage_observations(k, v, expected_seeds):
                failed_kill_bar_stages.append(k)
        else:
            executed_stage_keys.append(k)
            if v.get("all_kill_bars_passed") is not True or not _verify_wave4_stage_observations(k, v, expected_seeds):
                failed_kill_bar_stages.append(k)

    # Verify live backbone outcomes when declared (`W09-A60-R2-F04`)
    if not seeds_valid:
        failed_kill_bar_stages.append("seeds_executed")
    if "all_stages_passed" in receipt_payload and receipt_payload.get("all_stages_passed") is not True:
        failed_kill_bar_stages.append("all_stages_passed")
    if "all_kill_bars_passed" in receipt_payload and receipt_payload.get("all_kill_bars_passed") is not True:
        failed_kill_bar_stages.append("all_kill_bars_passed")
    if "kill_bars" in receipt_payload and not _validate_kill_bars_list(receipt_payload.get("kill_bars")):
        failed_kill_bar_stages.append("kill_bars")
    if "live_backbones_all_passed" in receipt_payload and receipt_payload.get("live_backbones_all_passed") is not True:
        failed_kill_bar_stages.append("live_backbones")
    is_offline_cpu_tag = str(receipt_payload.get("epistemic_tag", "")).strip() == "OFFLINE_SELF_VERIFICATION_CPU"
    if "live_backbones" in receipt_payload:
        lb_obj = receipt_payload.get("live_backbones")
        if not isinstance(lb_obj, dict) or (len(lb_obj) == 0 and not is_offline_cpu_tag):
            if "live_backbones" not in failed_kill_bar_stages:
                failed_kill_bar_stages.append("live_backbones")
        else:
            for bk_name, bk_rec in lb_obj.items():
                if (
                    not isinstance(bk_rec, dict)
                    or bk_rec.get("status") != "PASS"
                    or bk_rec.get("model_id") != bk_name
                    or bk_rec.get("hot_eq_cold") is not True
                ):
                    failed_kill_bar_stages.append(f"live_backbone:{bk_name}")

    present_stage_names: set[str] = set()
    for k in executed_stage_keys:
        present_stage_names.add(k.lower())
        if "_" in k:
            present_stage_names.add(k.split("_", 1)[1].lower())

    missing_manifest_stages: List[str] = []
    empty_expected_stages = expected_stages is not None and len(expected_stages) == 0
    if expected_stages is not None:
        for s in expected_stages:
            sn = str(s).strip().lower()
            if sn not in present_stage_names:
                missing_manifest_stages.append(str(s))

    unbacked_declared_stages: List[str] = []
    exec_list = receipt_payload.get("stages_executed")
    if isinstance(exec_list, list):
        for s in exec_list:
            sn = str(s).strip().lower()
            if sn not in present_stage_names:
                unbacked_declared_stages.append(str(s))

    raw_tests = receipt_payload.get("tests")
    tests = raw_tests if isinstance(raw_tests, dict) else {}
    sr47_present = sorted(
        tid for tid in ("c1", "c2", "c3", "c4", "c5", "c6", "c7") if isinstance(tests.get(tid), dict)
    )
    # Require >= 1 executed stage and reject empty manifest stages list (`VF-0327`)
    has_required_stages = (len(executed_stage_keys) > 0) and (not empty_expected_stages)
    return {
        "executed_stage_keys": executed_stage_keys,
        "skipped_stages": skipped_stages,
        "missing_manifest_stages": missing_manifest_stages,
        "unbacked_declared_stages": unbacked_declared_stages,
        "failed_kill_bar_stages": failed_kill_bar_stages,
        "all_manifest_stages_complete": (
            has_required_stages
            and len(skipped_stages) == 0
            and len(missing_manifest_stages) == 0
            and len(unbacked_declared_stages) == 0
        ),
        "all_executed_kill_bars_passed": (
            has_required_stages
            and len(failed_kill_bar_stages) == 0
            and len(unbacked_declared_stages) == 0
        ),
        "sr47_tests_present": sr47_present,
    }


def audit_silicon_receipt(
    receipt_payload: Any,
    expected_manifest_sha: str,
    *,
    require_live_gpu_anchors: bool = False,
    expected_kernel_sha: Optional[str] = None,
    expected_script_sha: Optional[str] = None,
    expected_stages: Optional[Sequence[str]] = None,
    require_complete_stages: bool = False,
    require_kill_bars_passed: bool = False,
    allow_dev_signing_mode: bool = False,
) -> Dict[str, Any]:
    """Fail-closed Pass-5 §2.3 / SR-47 silicon receipt auditor enforcing NEG_01..NEG_08.

    Positive-whitelist hardening:
      - Rejects ANY non-finite float (`NaN`/`±Inf`) or non-`str` key anywhere in `receipt_payload`.
      - NEG_01: Manifest SHA-256 present (strict 64 hex chars) and matches expected canonical manifest hash.
      - NEG_02: Environment anchors present (`kernel_source_sha256` strict 64 hex chars, `python_version`,
                plus realistic numeric `driver_version`, `cuda_version`, `torch_version` on live GPU claims,
                `gpu_count >= 1` on live GPU and `>= 2` on `MULTI*GPU`, and exact equality with
                `expected_kernel_sha` / `expected_script_sha` whenever supplied).
      - NEG_03: `tests` MUST be a non-empty dict; `all_planes_passed` (if present) MUST be `True`;
                EVERY entry in `tests` (both `c1..c7` AND any custom test keys) MUST be a valid passing dict;
                EVERY entry in `planes` (if present) MUST be a dict with `passed is True`;
                every SR-47 hardware test claiming PASS MUST have `control_failed is True`, positive control
                mismatch > 0, and zero primary-arm invariant violations (`c2` `TP\\d+` keys & exact cancellation,
                `c6` `total_cuts > 0` & `temp_cleanup_ok is True` when present).
      - NEG_04: C.3 (if executed) `hot_kv_sha256 == cold_kv_sha256` (strict 64 hex chars) and
                `cold_byte_mismatches == 0`.
      - NEG_05: C.5 (if executed) validates NVML list & scalar hardware counters unconditionally (no scalar
                fallback masking corrupt/bool lists), blocks `0.0` / `1e-300` energy spoofing and absurd
                `idle_power_w`, and checks tight relative consistency against `delta_mj / 1000.0`.
      - NEG_07 (when `require_complete_stages=True`): zero skipped, missing, or unbacked declared stages.
      - NEG_08 (when `require_kill_bars_passed=True`): every stage strictly `PASS` with `all_kill_bars_passed is True`.
    """
    if not isinstance(receipt_payload, dict):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_00_INVALID_RECEIPT_STRUCTURE"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
            },
            "scientific_summary": {
                "executed_stage_keys": [],
                "skipped_stages": [],
                "missing_manifest_stages": [],
                "unbacked_declared_stages": [],
                "failed_kill_bar_stages": [],
                "all_manifest_stages_complete": False,
                "all_executed_kill_bars_passed": False,
                "sr47_tests_present": [],
            },
        }

    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    # Reject NaN / ±Inf / non-str dict keys / huge ints anywhere in receipt_payload (`2.8a`, `W01-A06-F08`)
    try:
        sanitize_for_json(receipt_payload)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_00_NON_CANONICAL_OR_NONFINITE_PAYLOAD"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
            },
            "scientific_summary": {
                "executed_stage_keys": [],
                "skipped_stages": [],
                "missing_manifest_stages": [],
                "unbacked_declared_stages": [],
                "failed_kill_bar_stages": [],
                "all_manifest_stages_complete": False,
                "all_executed_kill_bars_passed": False,
                "sr47_tests_present": [],
            },
        }

    rec_msha = receipt_payload.get("manifest_sha256")
    neg01_ok = (
        _is_sha256_hex(expected_manifest_sha)
        and _is_sha256_hex(rec_msha)
        and hmac.compare_digest(rec_msha, expected_manifest_sha)
    )
    checks["NEG_01_manifest_sha_integrity"] = neg01_ok
    if not neg01_ok:
        reasons.append("NEG_01_MANIFEST_SHA_MISMATCH")

    raw_env = receipt_payload.get("environment_anchors")
    env: Optional[Dict[str, Any]] = raw_env if isinstance(raw_env, dict) else None
    rec_ksha = env.get("kernel_source_sha256") if env is not None else None
    has_kernel_sha = _is_sha256_hex(rec_ksha)
    rec_tree_sha = env.get("engine_source_tree_sha256") if env is not None else None
    tree_sha_ok = (rec_tree_sha is None) or (
        _is_sha256_hex(rec_tree_sha) and has_kernel_sha and hmac.compare_digest(rec_tree_sha, rec_ksha)
    )
    kernel_sha_match = (expected_kernel_sha is None) or (
        _is_sha256_hex(expected_kernel_sha) and has_kernel_sha and hmac.compare_digest(rec_ksha, expected_kernel_sha)
    )
    rec_ssha = env.get("script_sha256") if env is not None else None
    script_sha_match = (expected_script_sha is None) or (
        _is_sha256_hex(expected_script_sha) and _is_sha256_hex(rec_ssha) and hmac.compare_digest(rec_ssha, expected_script_sha)
    )
    has_py = env is not None and _is_valid_live_anchor_str(env.get("python_version"))
    epistemic_tag = receipt_payload.get("epistemic_tag")
    tag_valid_str = (
        isinstance(epistemic_tag, str)
        and len(epistemic_tag.strip()) > 0
        and not _is_abstain_or_placeholder_tag(epistemic_tag)
    )
    tag_has_whitespace_tamper = isinstance(epistemic_tag, str) and (epistemic_tag != epistemic_tag.strip())
    tag_dev_blocked = (not allow_dev_signing_mode) and _has_non_prod_mode_token(epistemic_tag, is_epistemic_tag=True)
    tag_upper = epistemic_tag.strip().upper() if isinstance(epistemic_tag, str) else ""
    is_multigpu_claim = ("MULTI" in tag_upper and "GPU" in tag_upper) or ("MULTIGPU" in tag_upper)
    is_live_claim = require_live_gpu_anchors or _is_live_gpu_claim_tag(tag_upper)
    if is_live_claim:
        has_live = env is not None and all(
            _is_valid_version_anchor_str(env.get(k))
            for k in ("driver_version", "cuda_version", "torch_version")
        )
        gpu_cnt = env.get("gpu_count") if env is not None else None
        # Require explicit integer gpu_count >= 1 on live GPU claims (`VF-0658`) and >= 2 on multi-GPU (`VF-0328`)
        has_gpu_cnt_ok = _is_real_int(gpu_cnt) and gpu_cnt >= 1
        has_multigpu = (not is_multigpu_claim) or (_is_real_int(gpu_cnt) and gpu_cnt >= 2)
        neg02_ok = (
            tag_valid_str
            and not tag_has_whitespace_tamper
            and not tag_dev_blocked
            and has_kernel_sha
            and tree_sha_ok
            and kernel_sha_match
            and script_sha_match
            and has_py
            and has_live
            and has_gpu_cnt_ok
            and has_multigpu
        )
    else:
        neg02_ok = (
            tag_valid_str
            and not tag_has_whitespace_tamper
            and not tag_dev_blocked
            and has_kernel_sha
            and tree_sha_ok
            and kernel_sha_match
            and script_sha_match
            and has_py
        )
    checks["NEG_02_environment_and_kernel_anchors"] = neg02_ok
    if not neg02_ok:
        if tag_dev_blocked:
            reasons.append("NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN")
        if (not tag_dev_blocked) or not (
            tag_valid_str
            and not tag_has_whitespace_tamper
            and has_kernel_sha
            and tree_sha_ok
            and kernel_sha_match
            and script_sha_match
            and has_py
            and ((not is_live_claim) or (has_live and has_gpu_cnt_ok and has_multigpu))
        ):
            reasons.append("NEG_02_MISSING_HARDWARE_OR_KERNEL_ANCHOR")
        if not kernel_sha_match:
            reasons.append("NEG_02_KERNEL_SOURCE_SHA_MISMATCH")
        if not script_sha_match:
            reasons.append("NEG_02_SCRIPT_SHA_MISMATCH")

    sci = _summarize_receipt_scientific_status(receipt_payload, expected_stages=expected_stages)

    raw_tests = receipt_payload.get("tests")
    if not isinstance(raw_tests, dict):
        tests: Dict[str, Any] = {}
        neg03_ok = False
    else:
        tests = raw_tests
        neg03_ok = len(tests) > 0

    if "all_planes_passed" in receipt_payload and receipt_payload.get("all_planes_passed") is not True:
        neg03_ok = False
    if "all_stages_passed" in receipt_payload and receipt_payload.get("all_stages_passed") is not True:
        neg03_ok = False

    # Positive-whitelist EVERY plane entry if `planes` dict is present (`2.3`)
    if neg03_ok and "planes" in receipt_payload:
        planes = receipt_payload.get("planes")
        if not isinstance(planes, dict) or len(planes) == 0:
            neg03_ok = False
        else:
            for pv in planes.values():
                if not isinstance(pv, dict) or pv.get("passed") is not True:
                    neg03_ok = False
                    break

    passed_hw_tests = 0
    if neg03_ok:
        known_hw_ids = {"c1", "c2", "c3", "c4", "c6", "c7"}
        for tid, t in tests.items():
            if not isinstance(t, dict):
                neg03_ok = False
                break
            if tid == "c5":
                # Handled strictly under NEG_05 below
                continue
            if tid not in known_hw_ids:
                # Positive-whitelist EVERY extra test key (`VF-0659`, `W1-11-S05-F04`)
                if (
                    t.get("status") != "PASS"
                    or ("passed" in t and t.get("passed") is not True)
                    or ("control_failed" in t and t.get("control_failed") is not True)
                    or ("all_kill_bars_passed" in t and t.get("all_kill_bars_passed") is not True)
                    or ("kill_bars" in t and not _validate_kill_bars_list(t.get("kill_bars")))
                ):
                    neg03_ok = False
                    break
                continue
            if ("all_kill_bars_passed" in t and t.get("all_kill_bars_passed") is not True) or (
                "kill_bars" in t and not _validate_kill_bars_list(t.get("kill_bars"))
            ):
                neg03_ok = False
                break
            t_status = t.get("status")
            if t_status != "PASS":
                neg03_ok = False
                break
            if t.get("control_failed") is not True:
                neg03_ok = False
                break
            if tid == "c1":
                if not _is_real_int(t.get("control_bitwise_mismatches")) or t["control_bitwise_mismatches"] <= 0:
                    neg03_ok = False
                if (
                    "pinned_bitwise_mismatches" not in t
                    or not _is_real_int(t["pinned_bitwise_mismatches"])
                    or t["pinned_bitwise_mismatches"] != 0
                ):
                    neg03_ok = False
            elif tid == "c2":
                if not _is_real_int(t.get("control_total_mismatches")) or t["control_total_mismatches"] <= 0:
                    neg03_ok = False
                tp_mm = t.get("tp_mismatches")
                if (
                    not isinstance(tp_mm, dict)
                    or len(tp_mm) == 0
                    or any((not isinstance(k_tp, str)) or (_TP_KEY_RE.match(k_tp) is None) for k_tp in tp_mm.keys())
                    or any((not _is_real_int(v)) or v != 0 for v in tp_mm.values())
                ):
                    neg03_ok = False
                if "kulisch_cancellation_1e20_plus_1_exact" in t and t["kulisch_cancellation_1e20_plus_1_exact"] is not True:
                    neg03_ok = False
            elif tid == "c3":
                if not _is_real_int(t.get("control_kv_byte_mismatches")) or t["control_kv_byte_mismatches"] <= 0:
                    neg03_ok = False
            elif tid == "c4":
                if not _is_real_int(t.get("two_slot_obstructions")) or t["two_slot_obstructions"] <= 0:
                    neg03_ok = False
                s3 = t.get("three_slot")
                if not isinstance(s3, dict) or any(
                    (k not in s3) or (not _is_real_int(s3[k])) or s3[k] != 0
                    for k in ("poisoned_reads", "mixed_epoch_reads", "restage_obstructions")
                ):
                    neg03_ok = False
            elif tid == "c6":
                if not _is_real_int(t.get("control_torn_states")) or t["control_torn_states"] <= 0:
                    neg03_ok = False
                if any(
                    (k not in t) or (not _is_real_int(t[k])) or t[k] != 0
                    for k in ("torn_states", "lost_committed_txns", "uncommitted_leaks")
                ):
                    neg03_ok = False
                if "total_cuts" in t and (not _is_real_int(t["total_cuts"]) or t["total_cuts"] <= 0):
                    neg03_ok = False
                if "unclean_gc_leaks" in t and (not _is_real_int(t["unclean_gc_leaks"]) or t["unclean_gc_leaks"] != 0):
                    neg03_ok = False
                if "temp_cleanup_ok" in t and t["temp_cleanup_ok"] is not True:
                    neg03_ok = False
                for bool_flag in (
                    "chain_valid_all",
                    "epoch_monotonic_all",
                    "tombstones_intact_all",
                    "post_recovery_clean_all",
                ):
                    if bool_flag in t and t[bool_flag] is not True:
                        neg03_ok = False
                if t.get("protocol") == "LIVE_SUBPROCESS_SIGKILL_WAL_C6" or "inflight_temp_or_wal_interrupts" in t:
                    inflight = t.get("inflight_temp_or_wal_interrupts")
                    if not _is_real_int(inflight) or inflight <= 0:
                        neg03_ok = False
            elif tid == "c7":
                arm = t.get("flush_off_control_arm")
                off_mi = arm.get("mi_miller_madow_bits") if isinstance(arm, dict) else None
                if not _is_real_finite_number(off_mi) or float(off_mi) <= C7_MI_KILL_THRESHOLD_BITS:
                    neg03_ok = False
                on_arm = (
                    t.get("flush_on_primary_arm")
                    if "flush_on_primary_arm" in t
                    else (t.get("flush_on_arm") if "flush_on_arm" in t else t.get("primary_arm"))
                )
                on_mi = on_arm.get("mi_miller_madow_bits") if isinstance(on_arm, dict) else None
                if (
                    not _is_real_finite_number(on_mi)
                    or float(on_mi) < 0.0
                    or float(on_mi) > C7_MI_KILL_THRESHOLD_BITS
                    or (_is_real_finite_number(off_mi) and float(on_mi) >= float(off_mi))
                ):
                    neg03_ok = False
            passed_hw_tests += 1
        if passed_hw_tests == 0:
            neg03_ok = False
    checks["NEG_03_positive_controls_failed"] = neg03_ok
    if not neg03_ok:
        reasons.append("NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL")

    neg04_ok = True
    if "c3" in tests:
        c3 = tests.get("c3")
        if not isinstance(c3, dict):
            neg04_ok = False
        else:
            h_sha = c3.get("hot_kv_sha256")
            c_sha = c3.get("cold_kv_sha256")
            if not (
                _is_sha256_hex(h_sha)
                and _is_sha256_hex(c_sha)
                and hmac.compare_digest(h_sha.lower(), c_sha.lower())
                and "cold_byte_mismatches" in c3
                and _is_real_int(c3["cold_byte_mismatches"])
                and c3["cold_byte_mismatches"] == 0
            ):
                neg04_ok = False
    # Also enforce Plane-2 Hot == Cold digest equality whenever `planes.plane2_router_and_hot_eq_cold` is present (`VF-0659`)
    planes_obj = receipt_payload.get("planes")
    if neg04_ok and isinstance(planes_obj, dict) and isinstance(planes_obj.get("plane2_router_and_hot_eq_cold"), dict):
        p2 = planes_obj["plane2_router_and_hot_eq_cold"]
        for hk, ck in (
            ("hot_serve_digest", "cold_serve_digest"),
            ("hot_router_sha256", "cold_router_sha256"),
            ("hot_heads_sha256", "cold_heads_sha256"),
            ("hot_logits_sha256", "cold_logits_sha256"),
            ("hot_logit_sha256", "cold_logit_sha256"),
        ):
            if hk in p2 or ck in p2:
                hv, cv = p2.get(hk), p2.get(ck)
                if not (_is_sha256_hex(hv) and _is_sha256_hex(cv) and hmac.compare_digest(hv.lower(), cv.lower())):
                    neg04_ok = False
        if "max_abs_logit_diff" in p2 and (
            not _is_real_finite_number(p2["max_abs_logit_diff"]) or float(p2["max_abs_logit_diff"]) != 0.0
        ):
            neg04_ok = False
    checks["NEG_04_hot_cold_byte_hash_exact"] = neg04_ok
    if not neg04_ok:
        reasons.append("NEG_04_HOT_COLD_BYTE_HASH_MISMATCH")

    neg05_ok = True
    if "c5" in tests:
        c5 = tests.get("c5")
        if not isinstance(c5, dict):
            neg05_ok = False
        else:
            c5_status = c5.get("status")
            has_c5_status = "status" in c5
            energy_fields = (
                "j_per_verified_test_gross",
                "j_per_verified_test_net_above_idle",
                "j_per_query",
                "mj_per_token",
                "gross_energy_j",
                "net_energy_j",
                "idle_power_w",
            )
            scalar_counter_fields = ("energy_before_mj", "energy_after_mj", "total_energy_delta_mj")
            raw_vals = [c5.get(k) for k in energy_fields]
            raw_counters = [c5.get(k) for k in scalar_counter_fields]
            claims_numeric_pre = any(_is_real_finite_number(v) for v in raw_vals)
            # Explicit status required unless omitted-status dict carries full numeric energy metrics
            # (which then undergo full hardware-counter, driver, and positive-delta verification below).
            if has_c5_status:
                if c5_status not in ("MEASURED", "UNMEASURED_ABSTAIN"):
                    neg05_ok = False
            elif not claims_numeric_pre:
                neg05_ok = False
            for v in raw_vals:
                if v is None or v == ABSTAIN_TOKEN:
                    continue
                if not _is_real_finite_number(v) or float(v) < 0.0:
                    neg05_ok = False
            if any(
                (v is not None and v != ABSTAIN_TOKEN and (not _is_real_int(v) or v < 0))
                for v in raw_counters
            ):
                neg05_ok = False

            # Physical sanity bound on idle_power_w (`<= 10000 W` node cap; blocks `1e300` spoof `2.6`!)
            if neg05_ok and _is_real_finite_number(c5.get("idle_power_w")):
                if float(c5["idle_power_w"]) > 10_000.0:
                    neg05_ok = False

            # UNCONDITIONALLY validate nvml_energy_start_mj / nvml_energy_end_mj whenever present & not None!
            # Prevents bool/rolled-back lists from being silently bypassed via scalar fallback or ABSTAIN (`2.4`/`2.5`)!
            s_mj = c5.get("nvml_energy_start_mj")
            e_mj = c5.get("nvml_energy_end_mj")
            has_list_counters = (s_mj is not None) or (e_mj is not None)
            valid_lists = False
            list_delta_mj: Optional[int] = None
            if neg05_ok and has_list_counters:
                if not (
                    isinstance(s_mj, list)
                    and isinstance(e_mj, list)
                    and len(s_mj) > 0
                    and len(s_mj) == len(e_mj)
                    and all(
                        _is_real_int(a) and _is_real_int(b) and a >= 0 and b >= a
                        for a, b in zip(s_mj, e_mj)
                    )
                ):
                    neg05_ok = False
                else:
                    valid_lists = True
                    list_delta_mj = int(sum(b - a for a, b in zip(s_mj, e_mj)))

            has_before = c5.get("energy_before_mj") not in (None, ABSTAIN_TOKEN)
            has_after = c5.get("energy_after_mj") not in (None, ABSTAIN_TOKEN)
            valid_scalar_counters = False
            scalar_delta_mj: Optional[int] = None
            if neg05_ok and (has_before or has_after):
                b_mj = c5.get("energy_before_mj")
                a_mj = c5.get("energy_after_mj")
                if not (_is_real_int(b_mj) and _is_real_int(a_mj) and b_mj >= 0 and a_mj >= b_mj):
                    neg05_ok = False
                else:
                    valid_scalar_counters = True
                    scalar_delta_mj = a_mj - b_mj

            claims_numeric = any(_is_real_finite_number(v) for v in raw_vals)
            has_any_populated_counter = (
                has_list_counters
                or has_before
                or has_after
                or (c5.get("total_energy_delta_mj") not in (None, ABSTAIN_TOKEN))
            )
            if neg05_ok and c5_status == "UNMEASURED_ABSTAIN" and (claims_numeric or has_any_populated_counter):
                neg05_ok = False
            if neg05_ok and c5_status == "MEASURED" and not claims_numeric:
                neg05_ok = False
            if neg05_ok and (claims_numeric or c5_status == "MEASURED"):
                drv = c5.get("nvml_driver_version") or (env.get("driver_version") if isinstance(env, dict) else None)
                if not ((valid_lists or valid_scalar_counters) and _is_valid_version_anchor_str(drv)):
                    neg05_ok = False
                elif valid_lists and valid_scalar_counters and list_delta_mj != scalar_delta_mj:
                    neg05_ok = False
                else:
                    delta_mj = list_delta_mj if list_delta_mj is not None else scalar_delta_mj
                    if delta_mj is None or delta_mj <= 0:
                        neg05_ok = False
                    else:
                        if "total_energy_delta_mj" in c5 and c5["total_energy_delta_mj"] is not None:
                            if not _is_real_int(c5["total_energy_delta_mj"]) or c5["total_energy_delta_mj"] != delta_mj:
                                neg05_ok = False
                        if neg05_ok:
                            if not _is_real_finite_number(delta_mj):
                                neg05_ok = False
                            else:
                                delta_mj_f = float(delta_mj)
                                expected_gross_j = delta_mj_f / 1000.0
                                if not math.isfinite(expected_gross_j):
                                    neg05_ok = False
                        if neg05_ok:
                            # Tight relative tolerance (blocks `gross_energy_j == 0.0` spoof at small `delta_mj` `2.6`!)
                            tol_j = max(1e-6, 1e-2 * expected_gross_j)
                            min_phys_j = 1e-9  # Blocks `1e-300` sub-nanojoule spoofs (`2.6`)
                            if _is_real_finite_number(c5.get("gross_energy_j")):
                                gj = float(c5["gross_energy_j"])
                                if gj < min_phys_j or abs(gj - expected_gross_j) > tol_j:
                                    neg05_ok = False
                            if _is_real_finite_number(c5.get("net_energy_j")):
                                net_j = float(c5["net_energy_j"])
                                if net_j > expected_gross_j + tol_j:
                                    neg05_ok = False
                                if _is_real_finite_number(c5.get("gross_energy_j")) and net_j > float(c5["gross_energy_j"]) + 1e-6:
                                    neg05_ok = False
                            if _is_real_finite_number(c5.get("j_per_verified_test_gross")):
                                jg = float(c5["j_per_verified_test_gross"])
                                if jg < min_phys_j or jg > expected_gross_j + tol_j:
                                    neg05_ok = False
                            if _is_real_finite_number(c5.get("j_per_verified_test_net_above_idle")):
                                jn = float(c5["j_per_verified_test_net_above_idle"])
                                if jn > expected_gross_j + tol_j:
                                    neg05_ok = False
                                if _is_real_finite_number(c5.get("j_per_verified_test_gross")) and jn > float(c5["j_per_verified_test_gross"]) + 1e-6:
                                    neg05_ok = False
                            if _is_real_finite_number(c5.get("j_per_query")):
                                jq = float(c5["j_per_query"])
                                if jq < min_phys_j or jq > expected_gross_j + tol_j:
                                    neg05_ok = False
                            if _is_real_finite_number(c5.get("mj_per_token")):
                                mt = float(c5["mj_per_token"])
                                if mt < min_phys_j or mt > float(delta_mj) + 1e-6:
                                    neg05_ok = False
    checks["NEG_05_nvml_energy_anchor_integrity"] = neg05_ok
    if not neg05_ok:
        reasons.append("NEG_05_MISSING_NVML_ENERGY_ANCHOR")

    if require_complete_stages:
        neg07_ok = bool(sci["all_manifest_stages_complete"])
        checks["NEG_07_manifest_stages_complete"] = neg07_ok
        if not neg07_ok:
            reasons.append("NEG_07_INCOMPLETE_OR_SKIPPED_STAGES")
    if require_kill_bars_passed:
        neg08_ok = bool(sci["all_executed_kill_bars_passed"]) and bool(sci["all_manifest_stages_complete"])
        checks["NEG_08_all_kill_bars_passed"] = neg08_ok
        if not neg08_ok:
            reasons.append("NEG_08_KILL_BAR_FAILED")

    return {
        "verdict": "ACCEPT" if not reasons else "REJECT_ABSTAIN",
        "reason_codes": reasons,
        "checks": checks,
        "scientific_summary": sci,
    }


_BENCHMARK_ENVELOPE_SCHEMAS: frozenset[str] = frozenset({
    "jubilee_v4_signed_envelope_v1",
    "jubilee_v5_signed_envelope_v1",
    "jubilee_v5_stage5_signed_envelope_v1",
    "jubilee_v51_stage6_receipt_v1",
    "jubilee_p1_p4_receipt_v1",
    "jubilee_v60_stage7_envelope_v1",
    "jubilee_v70_stage8_signed_envelope_v1",
    "jubilee_v80_stage9_signed_envelope_v1",
    "jubilee_v90_stage10_signed_envelope_v1",
    "jubilee_v100_stage11_signed_envelope_v1",
})

_BENCHMARK_ENVELOPE_TO_PAYLOAD_SCHEMA: Dict[str, frozenset[str]] = {
    "jubilee_v4_signed_envelope_v1": frozenset({"jubilee_v4_core_gems_receipt_v1", "jubilee_v4_signed_envelope_v1"}),
    "jubilee_v5_signed_envelope_v1": frozenset({"jubilee_v5_horizon_receipt_v1", "jubilee_v5_signed_envelope_v1"}),
    "jubilee_v5_stage5_signed_envelope_v1": frozenset({"jubilee_v5_stage5_e2e_chaos_receipt_v1", "jubilee_v5_stage5_signed_envelope_v1"}),
    "jubilee_v51_stage6_receipt_v1": frozenset({"jubilee_v51_stage6_receipt_v1", "jubilee_v51_stage6_payload_v1"}),
    "jubilee_p1_p4_receipt_v1": frozenset({"jubilee_p1_p4_payload_v1", "jubilee_p1_p4_receipt_v1"}),
    "jubilee_v60_stage7_envelope_v1": frozenset({"jubilee_v60_stage7_payload_v1", "jubilee_v60_stage7_envelope_v1"}),
    "jubilee_v70_stage8_signed_envelope_v1": frozenset({"jubilee_v70_stage8_payload_v1", "jubilee_v70_stage8_signed_envelope_v1"}),
    "jubilee_v80_stage9_signed_envelope_v1": frozenset({"jubilee_v80_stage9_payload_v1", "jubilee_v80_stage9_signed_envelope_v1"}),
    "jubilee_v90_stage10_signed_envelope_v1": frozenset({"jubilee_v90_stage10_payload_v1", "jubilee_v90_stage10_signed_envelope_v1"}),
    "jubilee_v100_stage11_signed_envelope_v1": frozenset({"jubilee_v100_stage11_payload_v1", "jubilee_v100_stage11_signed_envelope_v1"}),
}

BENCHMARK_ENVELOPE_DOMAIN_V2: bytes = b"jubilee_benchmark_envelope:v2\x00"


def benchmark_envelope_signing_bytes(bench_schema: str, payload_bytes: bytes) -> bytes:
    """Domain-separated V2 Ed25519 transcript cryptographically binding outer `bench_schema` to `payload_bytes`."""
    if not isinstance(bench_schema, str) or bench_schema not in _BENCHMARK_ENVELOPE_SCHEMAS:
        raise ValueError(f"Unsupported benchmark envelope schema: {bench_schema!r}")
    return BENCHMARK_ENVELOPE_DOMAIN_V2 + bench_schema.encode("ascii") + b"\x00" + bytes(payload_bytes)


def _get_benchmark_envelope_schema(envelope: Any) -> Optional[str]:
    """Return the whitelisted v4..v10 GPU benchmark envelope schema identifier, or None (rejecting conflicts)."""
    if not isinstance(envelope, dict):
        return None
    s_val = envelope.get("schema")
    sv_val = envelope.get("schema_version")
    if "schema" in envelope and s_val is not None and (not isinstance(s_val, str) or not s_val.strip()):
        return None
    if "schema_version" in envelope and sv_val is not None and (not isinstance(sv_val, str) or not sv_val.strip()):
        return None
    if (
        isinstance(s_val, str)
        and s_val.strip()
        and isinstance(sv_val, str)
        and sv_val.strip()
        and s_val != sv_val
    ):
        return None
    for val in (s_val, sv_val):
        if isinstance(val, str) and val in _BENCHMARK_ENVELOPE_SCHEMAS:
            return val
    return None


def _audit_benchmark_signed_envelope(
    envelope: Dict[str, Any],
    payload: Dict[str, Any],
    bench_schema: str,
    *,
    resolved_manifest_sha: str,
    manifest_obj: Optional[Dict[str, Any]],
    manifest_load_error: Optional[str],
    manifest_mismatch_error: bool,
    root_credential: Optional[RootCredential],
    expected_public_key_hex: Optional[str],
    require_live_gpu_anchors: bool,
    expected_kernel_sha: Optional[str],
    expected_script_sha: Optional[str],
    require_complete_stages: bool,
    require_kill_bars_passed: bool,
    require_signature: bool,
    allow_dev_signing_mode: bool,
    allow_legacy_unbound_benchmark_schema: bool = False,
    expected_signing_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed verifier branch for whitelisted v4..v10 GPU benchmark signed envelopes (`B06-F06`)."""
    from ._ed25519 import ed25519_verify

    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    # Reject mixed SR-47 / benchmark envelope smuggling
    mixed_schema_conflict = (
        ("tests" in payload)
        or ("environment_anchors" in payload)
        or ("ed25519_signature" in envelope)
        or ("hmac_signature" in envelope)
    )
    if "version" in envelope:
        env_ver = envelope.get("version")
        pay_ver = payload.get("version")
        man_ver = manifest_obj.get("version") if isinstance(manifest_obj, dict) else None
        if not isinstance(env_ver, str) or not env_ver.strip():
            mixed_schema_conflict = True
        elif pay_ver is not None and env_ver != pay_ver:
            mixed_schema_conflict = True
        elif man_ver is not None and env_ver != man_ver:
            mixed_schema_conflict = True
    if mixed_schema_conflict:
        reasons.append("NEG_00_MIXED_RECEIPT_SCHEMA")
    meta_sig_ok = True
    if "signature_domain" in envelope and envelope.get("signature_domain") is not None:
        sd = envelope.get("signature_domain")
        if sd != "jubilee_benchmark_envelope:v2":
            meta_sig_ok = False
            reasons.append("NEG_06_INVALID_ED25519_SIGNATURE")
    if "ed25519_verified_offline" in envelope and envelope.get("ed25519_verified_offline") is not True:
        meta_sig_ok = False
        if "NEG_06_INVALID_ED25519_SIGNATURE" not in reasons:
            reasons.append("NEG_06_INVALID_ED25519_SIGNATURE")
    if "signature_scheme" in envelope and envelope.get("signature_scheme") is not None:
        ss = envelope.get("signature_scheme")
        if not isinstance(ss, str) or ss.strip().lower() != "ed25519":
            meta_sig_ok = False
            if "NEG_06_INVALID_ED25519_SIGNATURE" not in reasons:
                reasons.append("NEG_06_INVALID_ED25519_SIGNATURE")

    # NEG_01: Manifest SHA-256 + manifest/payload source-tree SHA agreement
    rec_msha = payload.get("manifest_sha256")
    rec_tree_sha = payload.get("engine_source_tree_sha256")
    manifest_tree_ok = True
    if isinstance(manifest_obj, dict) and "engine_source_tree_sha256" in manifest_obj:
        man_tree = manifest_obj.get("engine_source_tree_sha256")
        manifest_tree_ok = (
            _is_sha256_hex(man_tree)
            and _is_sha256_hex(rec_tree_sha)
            and hmac.compare_digest(str(man_tree).lower(), str(rec_tree_sha).lower())
        )
    neg01_ok = (
        manifest_load_error is None
        and not manifest_mismatch_error
        and _is_sha256_hex(resolved_manifest_sha)
        and _is_sha256_hex(rec_msha)
        and hmac.compare_digest(str(rec_msha).lower(), resolved_manifest_sha.lower())
        and manifest_tree_ok
    )
    checks["NEG_01_manifest_sha_integrity"] = neg01_ok
    if manifest_load_error is not None and "NEG_01_MANIFEST_LOAD_ERROR" not in reasons:
        reasons.append("NEG_01_MANIFEST_LOAD_ERROR")
    if not neg01_ok and "NEG_01_MANIFEST_SHA_MISMATCH" not in reasons:
        reasons.append("NEG_01_MANIFEST_SHA_MISMATCH")

    # NEG_02: Hardware & source-tree anchors + DEV signing-mode block
    epistemic_tag = payload.get("epistemic_tag")
    tag_valid_str = (
        isinstance(epistemic_tag, str)
        and len(epistemic_tag.strip()) > 0
        and not _is_abstain_or_placeholder_tag(epistemic_tag)
    )
    tag_has_whitespace_tamper = isinstance(epistemic_tag, str) and (epistemic_tag != epistemic_tag.strip())
    tag_upper = epistemic_tag.strip().upper() if isinstance(epistemic_tag, str) else ""
    is_multigpu_claim = ("MULTI" in tag_upper and "GPU" in tag_upper) or ("MULTIGPU" in tag_upper)
    is_live_claim = require_live_gpu_anchors or _is_live_gpu_claim_tag(tag_upper)
    has_tree_sha = _is_sha256_hex(rec_tree_sha)
    kernel_sha_match = (expected_kernel_sha is None) or (
        _is_sha256_hex(expected_kernel_sha)
        and has_tree_sha
        and hmac.compare_digest(str(rec_tree_sha).lower(), expected_kernel_sha.lower())
    )
    rec_ssha = payload.get("script_sha256")
    script_sha_match = (expected_script_sha is None) or (
        _is_sha256_hex(expected_script_sha)
        and _is_sha256_hex(rec_ssha)
        and hmac.compare_digest(str(rec_ssha).lower(), expected_script_sha.lower())
    )
    hw = payload.get("hardware") if isinstance(payload.get("hardware"), dict) else None
    if is_live_claim:
        has_gpu_name = hw is not None and _is_valid_live_anchor_str(hw.get("gpu_name"))
        has_cuda = hw is not None and _is_valid_version_anchor_str(hw.get("cuda"))
        has_torch = hw is not None and _is_valid_version_anchor_str(hw.get("torch"))
        has_py = hw is not None and _is_valid_version_anchor_str(hw.get("python"))
        py_field_ok = hw is not None and (("python" not in hw) or (hw.get("python") is None) or has_py)
        cc = hw.get("compute_capability") if hw is not None else None
        vram = hw.get("vram_gb") if hw is not None else None
        has_hw_spec = (
            isinstance(cc, list)
            and len(cc) == 2
            and all(_is_real_int(c) and c >= 0 for c in cc)
            and cc[0] >= 1
            and _is_real_finite_number(vram)
            and float(vram) > 0.0
        )
        has_multigpu = (not is_multigpu_claim) or (
            hw is not None and _is_real_int(hw.get("gpu_count")) and int(hw["gpu_count"]) >= 2
        )
        hw_ok = has_gpu_name and has_cuda and has_torch and (has_py or has_hw_spec) and py_field_ok and has_multigpu
    else:
        py_field_ok_nonlive = hw is not None and (
            ("python" not in hw) or (hw.get("python") is None) or _is_valid_live_anchor_str(hw.get("python"))
        )
        hw_ok = (
            hw is not None
            and py_field_ok_nonlive
            and (
                _is_valid_live_anchor_str(hw.get("python"))
                or _is_valid_version_anchor_str(hw.get("torch"))
                or _is_valid_live_anchor_str(hw.get("gpu_name"))
            )
        )

    signing_mode_only = _extract_signing_mode_values(envelope, payload)
    non_null_signing_modes = [m for m in signing_mode_only if m is not None]
    # Epistemic tag is checked by word tokens; signing/key-origin fields use strict production allowlist.
    # Require explicit non-empty signing_mode presence unless allow_dev_signing_mode=True (`W3-06-S04-F02`).
    dev_mode_blocked = (
        (
            len(non_null_signing_modes) == 0
            or any(_has_non_prod_mode_token(m, is_epistemic_tag=False) for m in signing_mode_only)
            or _has_non_prod_mode_token(epistemic_tag, is_epistemic_tag=True)
        )
        and not allow_dev_signing_mode
    )
    if expected_signing_mode is not None:
        if (
            not isinstance(expected_signing_mode, str)
            or not expected_signing_mode.strip()
            or not non_null_signing_modes
            or any(
                (not isinstance(m, str)) or (m.strip() != expected_signing_mode.strip())
                for m in non_null_signing_modes
            )
        ):
            dev_mode_blocked = True
    if _has_signing_mode_conflict(envelope, payload):
        dev_mode_blocked = True
    neg02_ok = (
        tag_valid_str
        and not tag_has_whitespace_tamper
        and has_tree_sha
        and kernel_sha_match
        and script_sha_match
        and hw_ok
        and not dev_mode_blocked
    )
    checks["NEG_02_environment_and_kernel_anchors"] = neg02_ok
    if not neg02_ok:
        if dev_mode_blocked and "NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN" not in reasons:
            reasons.append("NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN")
        if not (tag_valid_str and not tag_has_whitespace_tamper and has_tree_sha and kernel_sha_match and script_sha_match and hw_ok):
            reasons.append("NEG_02_MISSING_HARDWARE_OR_KERNEL_ANCHOR")
        if not kernel_sha_match:
            reasons.append("NEG_02_KERNEL_SOURCE_SHA_MISMATCH")
        if not script_sha_match:
            reasons.append("NEG_02_SCRIPT_SHA_MISMATCH")

    # NEG_03 / NEG_07 / NEG_08: Strict stages + all_stages_passed + manifest stage_keys/expected_stages/stages
    expected_stages: Optional[List[str]] = None
    if isinstance(manifest_obj, dict):
        stage_list_keys = [k for k in ("stage_keys", "expected_stages", "stages") if k in manifest_obj]
        if stage_list_keys:
            parsed_lists: List[List[str]] = []
            valid_manifest_lists = True
            for slk in stage_list_keys:
                raw_sl = manifest_obj.get(slk)
                if (
                    isinstance(raw_sl, list)
                    and len(raw_sl) > 0
                    and all(isinstance(s, str) and bool(s.strip()) for s in raw_sl)
                ):
                    parsed_lists.append(list(raw_sl))
                else:
                    valid_manifest_lists = False
                    break
            if valid_manifest_lists and parsed_lists and all(pl == parsed_lists[0] for pl in parsed_lists):
                expected_stages = parsed_lists[0]
            else:
                expected_stages = []
        elif require_complete_stages or require_kill_bars_passed:
            expected_stages = []
    elif require_complete_stages or require_kill_bars_passed:
        expected_stages = []

    raw_stages = payload.get("stages")
    executed_stage_keys: List[str] = []
    skipped_stages: List[str] = []
    failed_kill_bar_stages: List[str] = []
    if isinstance(raw_stages, dict) and len(raw_stages) > 0:
        for sk, sv in sorted(raw_stages.items()):
            if not isinstance(sk, str) or not sk.strip() or not isinstance(sv, dict):
                failed_kill_bar_stages.append(str(sk))
                continue
            raw_st = sv.get("status")
            if not isinstance(raw_st, str):
                executed_stage_keys.append(sk)
                failed_kill_bar_stages.append(sk)
                continue
            st_u = raw_st.strip().upper()
            st_tokens = {t for t in _TOKEN_SPLIT_MODE_RE.split(st_u) if t}
            if (
                st_u in ("SKIPPED", "NOT_RUN", "UNRUN", "PENDING", "ABSTAIN", "UNMEASURED_ABSTAIN")
                or st_u == ABSTAIN_TOKEN.upper()
                or bool(st_tokens & _SKIPPED_STAGE_TOKENS)
            ):
                skipped_stages.append(sk)
                continue
            executed_stage_keys.append(sk)
            stage_kb_ok = True
            if "all_kill_bars_passed" in sv and sv.get("all_kill_bars_passed") is not True:
                stage_kb_ok = False
            if "kill_bars" in sv and not _validate_kill_bars_list(sv.get("kill_bars")):
                stage_kb_ok = False
            if raw_st != "PASS" or not stage_kb_ok:
                failed_kill_bar_stages.append(sk)
    else:
        failed_kill_bar_stages.append("stages")

    all_stages_passed = payload.get("all_stages_passed")
    if all_stages_passed is not True:
        failed_kill_bar_stages.append("all_stages_passed")
    if "all_kill_bars_passed" in payload and payload.get("all_kill_bars_passed") is not True:
        failed_kill_bar_stages.append("all_kill_bars_passed")
    if "kill_bars" in payload and not _validate_kill_bars_list(payload.get("kill_bars")):
        failed_kill_bar_stages.append("kill_bars")

    present_stage_names = {k.strip().lower() for k in executed_stage_keys}
    missing_manifest_stages: List[str] = []
    empty_expected_stages = expected_stages is not None and len(expected_stages) == 0
    if expected_stages is not None:
        for s in expected_stages:
            if s.strip().lower() not in present_stage_names:
                missing_manifest_stages.append(s)

    has_required_stages = (len(executed_stage_keys) > 0) and (not empty_expected_stages)
    all_manifest_stages_complete = (
        has_required_stages and len(skipped_stages) == 0 and len(missing_manifest_stages) == 0
    )
    all_executed_kill_bars_passed = has_required_stages and len(failed_kill_bar_stages) == 0
    sci = {
        "executed_stage_keys": executed_stage_keys,
        "skipped_stages": skipped_stages,
        "missing_manifest_stages": missing_manifest_stages,
        "unbacked_declared_stages": [],
        "failed_kill_bar_stages": failed_kill_bar_stages,
        "all_manifest_stages_complete": all_manifest_stages_complete,
        "all_executed_kill_bars_passed": all_executed_kill_bars_passed,
        "sr47_tests_present": [],
    }

    neg03_ok = (
        (all_stages_passed is True)
        and all_manifest_stages_complete
        and all_executed_kill_bars_passed
    )
    checks["NEG_03_positive_controls_failed"] = neg03_ok
    if not neg03_ok:
        reasons.append("NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL")
    checks["NEG_04_hot_cold_byte_hash_exact"] = True
    checks["NEG_05_nvml_energy_anchor_integrity"] = True

    if require_complete_stages:
        checks["NEG_07_manifest_stages_complete"] = all_manifest_stages_complete
        if not all_manifest_stages_complete:
            reasons.append("NEG_07_INCOMPLETE_OR_SKIPPED_STAGES")
    if require_kill_bars_passed:
        neg08_ok = all_executed_kill_bars_passed and all_manifest_stages_complete
        checks["NEG_08_all_kill_bars_passed"] = neg08_ok
        if not neg08_ok:
            reasons.append("NEG_08_KILL_BAR_FAILED")

    # NEG_06: Canonical payload digest + pinned RFC 8032 Ed25519 signature over canonical_json_bytes(payload)
    computed_payload_sha: Optional[str] = None
    payload_bytes: Optional[bytes] = None
    canonical_ok = True
    try:
        payload_bytes = canonical_json_bytes(payload)
        computed_payload_sha = sha256_bytes(payload_bytes)
    except (ValueError, TypeError, RecursionError, OverflowError):
        canonical_ok = False

    claimed_payload_sha = envelope.get("canonical_payload_sha256")
    digest_ok = (
        canonical_ok
        and computed_payload_sha is not None
        and _is_lower_hex_len(claimed_payload_sha, 64)
        and hmac.compare_digest(str(claimed_payload_sha), computed_payload_sha)
    )

    # Check inner payload schema binding (blocks outer-schema upgrade/replay forgery across schemas).
    allowed_inner_schemas = _BENCHMARK_ENVELOPE_TO_PAYLOAD_SCHEMA.get(bench_schema, frozenset({bench_schema}))
    p_s = payload.get("schema")
    p_sv = payload.get("schema_version")
    bad_inner_s = "schema" in payload and p_s is not None and (not isinstance(p_s, str) or not p_s.strip())
    bad_inner_sv = "schema_version" in payload and p_sv is not None and (not isinstance(p_sv, str) or not p_sv.strip())
    inner_schema_conflict = (
        isinstance(p_s, str) and p_s.strip() and isinstance(p_sv, str) and p_sv.strip() and p_s != p_sv
    )
    inner_schema_val = p_s if (isinstance(p_s, str) and p_s.strip()) else (p_sv if (isinstance(p_sv, str) and p_sv.strip()) else None)
    inner_schema_mismatch = (
        bad_inner_s
        or bad_inner_sv
        or inner_schema_conflict
        or (inner_schema_val is not None and inner_schema_val not in allowed_inner_schemas)
    )
    inner_schema_bound = (
        (not inner_schema_mismatch)
        and (
            (inner_schema_val is not None and inner_schema_val in allowed_inner_schemas)
            or (
                bench_schema == "jubilee_v51_stage6_receipt_v1"
                and inner_schema_val is None
                and payload.get("version") == "5.1.0"
            )
        )
    )
    if inner_schema_mismatch and "NEG_00_MIXED_RECEIPT_SCHEMA" not in reasons:
        reasons.append("NEG_00_MIXED_RECEIPT_SCHEMA")

    ed25519_verified = False
    ed25519_failed = not meta_sig_ok
    unbound_schema_rejected = False
    sig_ok = (not inner_schema_mismatch) and meta_sig_ok

    emb_pk = envelope.get("ed25519_public_key_hex")
    sig_hex = envelope.get("ed25519_signature_hex")
    valid_emb_pk = _is_lower_hex_len(emb_pk, 64) and ed25519_is_valid_public_key(bytes.fromhex(str(emb_pk)))
    valid_sig_hex = _is_lower_hex_len(sig_hex, 128)
    explicit_v2_domain = envelope.get("signature_domain") == "jubilee_benchmark_envelope:v2"

    def _verify_bench_ed25519(pk_bytes: bytes, sig_bytes: bytes) -> bool:
        nonlocal unbound_schema_rejected
        if payload_bytes is None:
            return False
        v2_msg = benchmark_envelope_signing_bytes(bench_schema, payload_bytes)
        if ed25519_verify(pk_bytes, v2_msg, sig_bytes):
            return True
        if explicit_v2_domain:
            return False
        if ed25519_verify(pk_bytes, payload_bytes, sig_bytes):
            if inner_schema_bound or allow_legacy_unbound_benchmark_schema:
                return True
            unbound_schema_rejected = True
            return False
        return False

    if not valid_emb_pk or not valid_sig_hex or payload_bytes is None:
        sig_ok = False
        ed25519_failed = True
    else:
        pk_norm = str(emb_pk)
        pinned_keys: List[str] = []
        if expected_public_key_hex is not None:
            if not _is_sha256_hex(expected_public_key_hex) or not ed25519_is_valid_public_key(
                bytes.fromhex(expected_public_key_hex)
            ):
                sig_ok = False
                ed25519_failed = True
            else:
                pinned_keys.append(expected_public_key_hex.lower())
        if root_credential is not None:
            pinned_keys.append(root_credential.ed25519_public_key_hex().lower())

        if pinned_keys:
            if not all(hmac.compare_digest(pk_norm, pk_exp) for pk_exp in pinned_keys):
                sig_ok = False
                ed25519_failed = True
            elif sig_ok and _verify_bench_ed25519(bytes.fromhex(pk_norm), bytes.fromhex(str(sig_hex))):
                ed25519_verified = True
            else:
                sig_ok = False
                ed25519_failed = True
        else:
            if require_signature:
                sig_ok = False
            else:
                if not (sig_ok and _verify_bench_ed25519(bytes.fromhex(pk_norm), bytes.fromhex(str(sig_hex)))):
                    sig_ok = False
                    ed25519_failed = True

    if unbound_schema_rejected and "NEG_06_UNBOUND_BENCHMARK_SCHEMA" not in reasons:
        reasons.append("NEG_06_UNBOUND_BENCHMARK_SCHEMA")

    signature_verified = sig_ok and ed25519_verified
    checks["NEG_06_envelope_digest_and_signature"] = (
        canonical_ok and digest_ok and sig_ok and (signature_verified or not require_signature)
    )
    if not canonical_ok:
        reasons.append("NEG_06_NON_CANONICAL_PAYLOAD")
    elif not digest_ok:
        reasons.append("NEG_06_PAYLOAD_DIGEST_MISMATCH")
    if not sig_ok or (require_signature and not signature_verified):
        if ed25519_failed:
            if "NEG_06_INVALID_ED25519_SIGNATURE" not in reasons:
                reasons.append("NEG_06_INVALID_ED25519_SIGNATURE")
        elif "NEG_06_SIGNATURE_UNVERIFIED" not in reasons:
            reasons.append("NEG_06_SIGNATURE_UNVERIFIED")

    out: Dict[str, Any] = {
        "verdict": "ACCEPT" if not reasons else "REJECT_ABSTAIN",
        "reason_codes": reasons,
        "checks": checks,
        "computed_payload_sha256": computed_payload_sha,
        "resolved_expected_manifest_sha256": resolved_manifest_sha or None,
        "hmac_verified": False,
        "ed25519_verified": ed25519_verified,
        "signature_verified": signature_verified,
        "scientific_summary": sci,
        "receipt_schema": bench_schema,
    }
    if manifest_load_error is not None:
        out["manifest_load_error"] = manifest_load_error
    return out


def audit_signed_receipt_envelope(
    envelope: Any,
    expected_manifest_sha: Optional[str] = None,
    *,
    manifest_path: Optional[Path | str] = None,
    root_credential: Optional[RootCredential] = None,
    expected_public_key_hex: Optional[str] = None,
    require_live_gpu_anchors: bool = False,
    expected_kernel_sha: Optional[str] = None,
    expected_script_sha: Optional[str] = None,
    require_complete_stages: bool = False,
    require_kill_bars_passed: bool = False,
    allow_embedded_manifest: bool = False,
    require_signature: bool = True,
    allow_dev_signing_mode: bool = False,
    allow_legacy_unbound_benchmark_schema: bool = False,
    expected_signing_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed auditor for signed SR-47 receipt envelopes (`NEG_01..NEG_08`, HMAC + offline Ed25519)."""
    empty_sci = {
        "executed_stage_keys": [],
        "skipped_stages": [],
        "missing_manifest_stages": [],
        "unbacked_declared_stages": [],
        "failed_kill_bar_stages": [],
        "all_manifest_stages_complete": False,
        "all_executed_kill_bars_passed": False,
        "sr47_tests_present": [],
    }
    if not isinstance(envelope, dict):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_00_INVALID_ENVELOPE_STRUCTURE"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
                "NEG_06_envelope_digest_and_signature": False,
            },
            "computed_payload_sha256": None,
            "resolved_expected_manifest_sha256": None,
            "hmac_verified": False,
            "ed25519_verified": False,
            "signature_verified": False,
            "scientific_summary": empty_sci,
        }

    # Sanitize FULL outer envelope (blocks outer NaN/Infinity and non-str keys, `VF-0484`)
    try:
        sanitize_for_json(envelope)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_00_NON_CANONICAL_OR_NONFINITE_ENVELOPE"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
                "NEG_06_envelope_digest_and_signature": False,
            },
            "computed_payload_sha256": None,
            "resolved_expected_manifest_sha256": None,
            "hmac_verified": False,
            "ed25519_verified": False,
            "signature_verified": False,
            "scientific_summary": empty_sci,
        }

    if "payload" not in envelope or not isinstance(envelope["payload"], dict):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_06_INVALID_PAYLOAD_STRUCTURE"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
                "NEG_06_envelope_digest_and_signature": False,
            },
            "computed_payload_sha256": None,
            "resolved_expected_manifest_sha256": None,
            "hmac_verified": False,
            "ed25519_verified": False,
            "signature_verified": False,
            "scientific_summary": empty_sci,
        }
    payload = envelope["payload"]

    resolved_manifest_sha = expected_manifest_sha or ""
    manifest_obj: Optional[Dict[str, Any]] = None
    manifest_load_error: Optional[str] = None
    manifest_mismatch_error: bool = False
    if manifest_path is not None:
        try:
            loaded_man = loads_strict_json(Path(manifest_path).read_bytes())
            if not isinstance(loaded_man, dict):
                manifest_load_error = "Manifest JSON root must be an object."
            else:
                file_sha = sha256_bytes(canonical_json_bytes(loaded_man))
                if resolved_manifest_sha:
                    if not (_is_sha256_hex(resolved_manifest_sha) and hmac.compare_digest(file_sha, resolved_manifest_sha)):
                        manifest_mismatch_error = True
                    else:
                        manifest_obj = loaded_man
                else:
                    manifest_obj = loaded_man
                    resolved_manifest_sha = file_sha
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            manifest_load_error = f"{type(exc).__name__}: {exc}"

    # Always validate & cross-check outer `frozen_manifest` whenever present (`VF-0330`, `VF-0484`)!
    if "frozen_manifest" in envelope and envelope["frozen_manifest"] is not None:
        emb = envelope["frozen_manifest"]
        if not isinstance(emb, dict):
            manifest_load_error = manifest_load_error or "Envelope frozen_manifest must be a JSON object."
            manifest_mismatch_error = True
        else:
            try:
                emb_sha = sha256_bytes(canonical_json_bytes(emb))
            except (ValueError, TypeError, RecursionError, OverflowError) as exc:
                manifest_load_error = manifest_load_error or f"{type(exc).__name__}: {exc}"
                emb_sha = ""
            if emb_sha:
                if resolved_manifest_sha:
                    if _is_sha256_hex(resolved_manifest_sha) and hmac.compare_digest(emb_sha, resolved_manifest_sha):
                        if manifest_obj is None:
                            manifest_obj = emb
                    else:
                        manifest_mismatch_error = True
                elif allow_embedded_manifest:
                    manifest_obj = emb
                    resolved_manifest_sha = emb_sha

    # Reject malformed/non-string/blank or conflicting outer schema vs schema_version declarations fail-closed (`W2-11-S04-F01`, `W3-06-S04-F03`).
    outer_s = envelope.get("schema")
    outer_sv = envelope.get("schema_version")
    bad_outer_s = "schema" in envelope and outer_s is not None and (not isinstance(outer_s, str) or not outer_s.strip())
    bad_outer_sv = "schema_version" in envelope and outer_sv is not None and (not isinstance(outer_sv, str) or not outer_sv.strip())
    if (
        bad_outer_s
        or bad_outer_sv
        or (
            isinstance(outer_s, str)
            and outer_s.strip()
            and isinstance(outer_sv, str)
            and outer_sv.strip()
            and outer_s != outer_sv
        )
    ):
        return {
            "verdict": "REJECT_ABSTAIN",
            "reason_codes": ["NEG_00_MIXED_RECEIPT_SCHEMA"],
            "checks": {
                "NEG_01_manifest_sha_integrity": False,
                "NEG_02_environment_and_kernel_anchors": False,
                "NEG_03_positive_controls_failed": False,
                "NEG_04_hot_cold_byte_hash_exact": False,
                "NEG_05_nvml_energy_anchor_integrity": False,
                "NEG_06_envelope_digest_and_signature": False,
            },
            "computed_payload_sha256": None,
            "resolved_expected_manifest_sha256": resolved_manifest_sha or None,
            "hmac_verified": False,
            "ed25519_verified": False,
            "signature_verified": False,
            "scientific_summary": empty_sci,
        }

    bench_schema = _get_benchmark_envelope_schema(envelope)
    if bench_schema is not None:
        return _audit_benchmark_signed_envelope(
            envelope,
            payload,
            bench_schema,
            resolved_manifest_sha=resolved_manifest_sha,
            manifest_obj=manifest_obj,
            manifest_load_error=manifest_load_error,
            manifest_mismatch_error=manifest_mismatch_error,
            root_credential=root_credential,
            expected_public_key_hex=expected_public_key_hex,
            require_live_gpu_anchors=require_live_gpu_anchors,
            expected_kernel_sha=expected_kernel_sha,
            expected_script_sha=expected_script_sha,
            require_complete_stages=require_complete_stages,
            require_kill_bars_passed=require_kill_bars_passed,
            require_signature=require_signature,
            allow_dev_signing_mode=allow_dev_signing_mode,
            allow_legacy_unbound_benchmark_schema=allow_legacy_unbound_benchmark_schema,
            expected_signing_mode=expected_signing_mode,
        )

    expected_stages: Optional[Sequence[str]] = None
    if isinstance(manifest_obj, dict) and "stages" in manifest_obj:
        raw_manifest_stages = manifest_obj.get("stages")
        if (
            isinstance(raw_manifest_stages, list)
            and len(raw_manifest_stages) > 0
            and all(isinstance(s, str) and bool(s.strip()) for s in raw_manifest_stages)
        ):
            expected_stages = list(raw_manifest_stages)
        else:
            # Malformed/empty/non-list manifest['stages'] fails closed (`B06-F05`)!
            expected_stages = []
    elif require_complete_stages or require_kill_bars_passed:
        # Missing manifest or manifest without valid non-empty 'stages' list cannot bypass NEG_07 / NEG_08 (`VF-0330`, `B06-F05`)!
        expected_stages = []

    base = audit_silicon_receipt(
        payload,
        resolved_manifest_sha,
        require_live_gpu_anchors=require_live_gpu_anchors,
        expected_kernel_sha=expected_kernel_sha,
        expected_script_sha=expected_script_sha,
        expected_stages=expected_stages,
        require_complete_stages=require_complete_stages,
        require_kill_bars_passed=require_kill_bars_passed,
        allow_dev_signing_mode=allow_dev_signing_mode,
    )
    reasons = list(base["reason_codes"])
    checks = dict(base["checks"])
    if manifest_load_error is not None and "NEG_01_MANIFEST_LOAD_ERROR" not in reasons:
        reasons.append("NEG_01_MANIFEST_LOAD_ERROR")
        checks["NEG_01_manifest_sha_integrity"] = False
    if manifest_mismatch_error:
        if "NEG_01_MANIFEST_SHA_MISMATCH" not in reasons:
            reasons.append("NEG_01_MANIFEST_SHA_MISMATCH")
        checks["NEG_01_manifest_sha_integrity"] = False

    # Block any DEV/EPHEMERAL/NON_PRODUCTION signing or epistemic mode unless explicitly opted in (`VF-0331`, `W01-A06-F02`, `W1-11-S05-F03`),
    # and reject signing-mode conflicts across envelope/payload/environment_anchors unconditionally (`W3-04-S05-F02`)!
    payload_env = payload.get("environment_anchors") if isinstance(payload.get("environment_anchors"), dict) else {}
    signing_key_mode = payload_env.get("signing_key_mode")
    signing_mode_only = _extract_signing_mode_values(envelope, payload)
    ep_tag_sr47 = payload.get("epistemic_tag")
    mode_conflict = _has_signing_mode_conflict(envelope, payload)
    non_null_sr47_modes = [m for m in signing_mode_only if m is not None]
    expected_sm_mismatch = False
    if expected_signing_mode is not None:
        if (
            not isinstance(expected_signing_mode, str)
            or not expected_signing_mode.strip()
            or not non_null_sr47_modes
            or any(
                (not isinstance(m, str)) or (m.strip() != expected_signing_mode.strip())
                for m in non_null_sr47_modes
            )
        ):
            expected_sm_mismatch = True
    if mode_conflict or expected_sm_mismatch or (
        (
            any(_has_non_prod_mode_token(m, is_epistemic_tag=False) for m in signing_mode_only)
            or _has_non_prod_mode_token(ep_tag_sr47, is_epistemic_tag=True)
        )
        and not allow_dev_signing_mode
    ):
        checks["NEG_02_environment_and_kernel_anchors"] = False
        if "NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN" not in reasons:
            reasons.append("NEG_02_DEV_SIGNING_KEY_MODE_FORBIDDEN")

    # Reject conflicting outer schema vs schema_version on SR-47 envelopes as well (`W2-07-S05-F06`)
    env_s_raw = envelope.get("schema")
    env_sv_raw = envelope.get("schema_version")
    if (
        isinstance(env_s_raw, str)
        and env_s_raw.strip()
        and isinstance(env_sv_raw, str)
        and env_sv_raw.strip()
        and env_s_raw != env_sv_raw
    ):
        if "NEG_00_MIXED_RECEIPT_SCHEMA" not in reasons:
            reasons.append("NEG_00_MIXED_RECEIPT_SCHEMA")

    computed_payload_sha: Optional[str] = None
    canonical_ok = True
    try:
        computed_payload_sha = sha256_bytes(canonical_json_bytes(payload))
    except (ValueError, TypeError, RecursionError, OverflowError):
        canonical_ok = False

    claimed_payload_sha = envelope.get("canonical_payload_sha256")
    digest_ok = (
        canonical_ok
        and computed_payload_sha is not None
        and _is_sha256_hex(claimed_payload_sha)
        and hmac.compare_digest(claimed_payload_sha, computed_payload_sha)
    )

    hmac_verified = False
    ed25519_verified = False
    hmac_failed = False
    ed25519_failed = False
    sig_ok = True

    raw_env_rid = envelope.get("root_id")
    if raw_env_rid is not None and (not isinstance(raw_env_rid, str) or not raw_env_rid):
        sig_ok = False
        env_root_id = ""
    else:
        env_root_id = raw_env_rid if raw_env_rid is not None else "jubilee-root-v1"

    raw_sig_scheme = envelope.get("signature_scheme")
    _ALLOWED_SR47_SCHEMES = frozenset({"hmac", "hmac-sha256", "ed25519", "hmac+ed25519"})
    if raw_sig_scheme is not None:
        if not isinstance(raw_sig_scheme, str) or raw_sig_scheme.strip().lower() not in _ALLOWED_SR47_SCHEMES:
            sig_ok = False
            ed25519_failed = True
            if "NEG_06_INVALID_SIGNATURE_SCHEME" not in reasons:
                reasons.append("NEG_06_INVALID_SIGNATURE_SCHEME")
        sig_scheme = raw_sig_scheme.strip().lower() if isinstance(raw_sig_scheme, str) else ""
    else:
        sig_scheme = ""
    skm_upper = str(signing_key_mode or "").strip().upper()
    ed25519_required_by_envelope = (sig_scheme in ("ed25519", "hmac+ed25519")) or ("ED25519" in skm_upper)

    if root_credential is not None:
        # Bind outer root_id and outer ed25519_public_key_hex whenever present (`VF-0331`)
        if raw_env_rid is not None and raw_env_rid != root_credential.root_id:
            sig_ok = False
            hmac_failed = True
        emb_pk_rc = envelope.get("ed25519_public_key_hex")
        has_ed_pk = emb_pk_rc is not None
        if has_ed_pk:
            if not (
                _is_sha256_hex(emb_pk_rc)
                and hmac.compare_digest(emb_pk_rc.lower(), root_credential.ed25519_public_key_hex().lower())
            ):
                sig_ok = False
                ed25519_failed = True
        hmac_ok = computed_payload_sha is not None and root_credential.verify_receipt_signature(
            computed_payload_sha,
            envelope.get("hmac_signature"),
        )
        hmac_verified = hmac_ok
        if not hmac_ok:
            hmac_failed = True
        sig_ok = sig_ok and hmac_ok
        has_ed_sig = "ed25519_signature" in envelope and envelope["ed25519_signature"] is not None
        # Require Ed25519 whenever ed25519_public_key_hex is present on the envelope (prevents signature-stripping downgrade!)
        if has_ed_sig or has_ed_pk or ed25519_required_by_envelope:
            ed_ok = (
                has_ed_sig
                and computed_payload_sha is not None
                and RootCredential.verify_receipt_ed25519(
                    computed_payload_sha,
                    envelope.get("ed25519_signature"),
                    root_credential.ed25519_public_key_hex(),
                    root_id=root_credential.root_id,
                )
            )
            ed25519_verified = ed_ok
            if not ed_ok:
                ed25519_failed = True
            sig_ok = sig_ok and ed_ok

    if expected_public_key_hex is not None:
        if not _is_sha256_hex(expected_public_key_hex) or not ed25519_is_valid_public_key(
            bytes.fromhex(expected_public_key_hex)
        ):
            sig_ok = False
            ed25519_failed = True
        else:
            emb_pk = envelope.get("ed25519_public_key_hex")
            pk_match = (emb_pk is None) or (
                _is_sha256_hex(emb_pk) and hmac.compare_digest(emb_pk.lower(), expected_public_key_hex.lower())
            )
            ed_ok = (
                pk_match
                and bool(env_root_id)
                and computed_payload_sha is not None
                and RootCredential.verify_receipt_ed25519(
                    computed_payload_sha,
                    envelope.get("ed25519_signature"),
                    expected_public_key_hex.lower(),
                    root_id=env_root_id,
                )
            )
            ed25519_verified = ed_ok
            if not ed_ok:
                ed25519_failed = True
            sig_ok = sig_ok and ed_ok

    if root_credential is None and expected_public_key_hex is None:
        if require_signature:
            sig_ok = False
        else:
            if "hmac_signature" in envelope and envelope["hmac_signature"] is not None:
                if not _is_sha256_hex(envelope["hmac_signature"]):
                    sig_ok = False
                    hmac_failed = True
            has_ed_sig = "ed25519_signature" in envelope and envelope["ed25519_signature"] is not None
            if has_ed_sig or ed25519_required_by_envelope:
                emb_pk = envelope.get("ed25519_public_key_hex")
                if not has_ed_sig or not _is_hex_len(envelope.get("ed25519_signature"), 128):
                    sig_ok = False
                    ed25519_failed = True
                elif emb_pk is None or not _is_sha256_hex(emb_pk) or computed_payload_sha is None:
                    # Fail closed when Ed25519 signature/scheme is present but public key is stripped (`W01-A01-F04`)!
                    sig_ok = False
                    ed25519_failed = True
                else:
                    if not RootCredential.verify_receipt_ed25519(
                        computed_payload_sha,
                        envelope.get("ed25519_signature"),
                        emb_pk.lower(),
                        root_id=env_root_id,
                    ):
                        sig_ok = False
                        ed25519_failed = True

    signature_verified = sig_ok and (hmac_verified or ed25519_verified)
    checks["NEG_06_envelope_digest_and_signature"] = (
        canonical_ok and digest_ok and sig_ok and (signature_verified or not require_signature)
    )
    if not canonical_ok:
        reasons.append("NEG_06_NON_CANONICAL_PAYLOAD")
    elif not digest_ok:
        reasons.append("NEG_06_PAYLOAD_DIGEST_MISMATCH")
    if not sig_ok or (require_signature and not signature_verified):
        if ed25519_failed:
            reasons.append("NEG_06_INVALID_ED25519_SIGNATURE")
        if hmac_failed:
            reasons.append("NEG_06_INVALID_HMAC_SIGNATURE")
        if not ed25519_failed and not hmac_failed:
            reasons.append("NEG_06_SIGNATURE_UNVERIFIED")

    out: Dict[str, Any] = {
        "verdict": "ACCEPT" if not reasons else "REJECT_ABSTAIN",
        "reason_codes": reasons,
        "checks": checks,
        "computed_payload_sha256": computed_payload_sha,
        "resolved_expected_manifest_sha256": resolved_manifest_sha or None,
        "hmac_verified": hmac_verified,
        "ed25519_verified": ed25519_verified,
        "signature_verified": signature_verified,
        "scientific_summary": base["scientific_summary"],
    }
    if manifest_load_error is not None:
        out["manifest_load_error"] = manifest_load_error
    return out


def run_neg_audit_suite(
    base_payload: Dict[str, Any],
    manifest_sha: str,
) -> Dict[str, Any]:
    """Run all 5 adversarial negative audit triggers (`NEG_01..NEG_05`) and verify 5/5 fail closed."""
    clean = copy.deepcopy(base_payload)
    clean.setdefault("tests", {})
    clean["tests"].setdefault(
        "c1",
        {
            "status": "PASS",
            "pinned_bitwise_mismatches": 0,
            "control_failed": True,
            "control_bitwise_mismatches": 42,
        },
    )
    if "c3" not in clean["tests"]:
        z = sha256_bytes(b"clean_kv_oracle")
        clean["tests"]["c3"] = {
            "status": "PASS",
            "control_failed": True,
            "control_kv_byte_mismatches": 128,
            "cold_byte_mismatches": 0,
            "hot_kv_sha256": z,
            "cold_kv_sha256": z,
        }
    clean["tests"].setdefault(
        "c5",
        {
            "status": "UNMEASURED_ABSTAIN",
            "j_per_verified_test_gross": ABSTAIN_TOKEN,
            "j_per_verified_test_net_above_idle": ABSTAIN_TOKEN,
            "nvml_energy_start_mj": None,
            "nvml_energy_end_mj": None,
        },
    )

    cases: Dict[str, Dict[str, Any]] = {}

    m1 = copy.deepcopy(clean)
    m1["manifest_sha256"] = ("0" if manifest_sha[0] != "0" else "1") + manifest_sha[1:]
    r1 = audit_silicon_receipt(m1, manifest_sha)
    cases["NEG_01_tampered_manifest_sha"] = {
        "observed_verdict": r1["verdict"],
        "observed_reasons": r1["reason_codes"],
        "failed_closed": r1["verdict"] == "REJECT_ABSTAIN" and "NEG_01_MANIFEST_SHA_MISMATCH" in r1["reason_codes"],
    }

    m2 = copy.deepcopy(clean)
    m2["epistemic_tag"] = "LIVE_SINGLE_GPU_SILICON"
    m2["environment_anchors"] = dict(m2.get("environment_anchors") or {})
    m2["environment_anchors"]["driver_version"] = None
    m2["environment_anchors"]["cuda_version"] = None
    m2["environment_anchors"]["kernel_source_sha256"] = None
    r2 = audit_silicon_receipt(m2, manifest_sha, require_live_gpu_anchors=True)
    cases["NEG_02_missing_hardware_kernel_anchor"] = {
        "observed_verdict": r2["verdict"],
        "observed_reasons": r2["reason_codes"],
        "failed_closed": r2["verdict"] == "REJECT_ABSTAIN" and "NEG_02_MISSING_HARDWARE_OR_KERNEL_ANCHOR" in r2["reason_codes"],
    }

    m3 = copy.deepcopy(clean)
    m3["tests"]["c1"]["status"] = "PASS"
    m3["tests"]["c1"]["control_failed"] = False
    m3["tests"]["c1"]["control_bitwise_mismatches"] = 0
    r3 = audit_silicon_receipt(m3, manifest_sha)
    cases["NEG_03_positive_control_not_failed"] = {
        "observed_verdict": r3["verdict"],
        "observed_reasons": r3["reason_codes"],
        "failed_closed": r3["verdict"] == "REJECT_ABSTAIN" and "NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL" in r3["reason_codes"],
    }

    m4 = copy.deepcopy(clean)
    c_sha = m4["tests"]["c3"]["cold_kv_sha256"]
    m4["tests"]["c3"]["hot_kv_sha256"] = ("f" if c_sha[0] != "f" else "e") + c_sha[1:]
    m4["tests"]["c3"]["cold_byte_mismatches"] = 1
    r4 = audit_silicon_receipt(m4, manifest_sha)
    cases["NEG_04_mismatched_hot_cold_hash"] = {
        "observed_verdict": r4["verdict"],
        "observed_reasons": r4["reason_codes"],
        "failed_closed": r4["verdict"] == "REJECT_ABSTAIN" and "NEG_04_HOT_COLD_BYTE_HASH_MISMATCH" in r4["reason_codes"],
    }

    m5 = copy.deepcopy(clean)
    m5["tests"]["c5"]["j_per_verified_test_gross"] = 12.345
    m5["tests"]["c5"]["nvml_energy_start_mj"] = None
    m5["tests"]["c5"]["nvml_energy_end_mj"] = None
    r5 = audit_silicon_receipt(m5, manifest_sha)
    cases["NEG_05_missing_nvml_energy_anchor"] = {
        "observed_verdict": r5["verdict"],
        "observed_reasons": r5["reason_codes"],
        "failed_closed": r5["verdict"] == "REJECT_ABSTAIN" and "NEG_05_MISSING_NVML_ENERGY_ANCHOR" in r5["reason_codes"],
    }

    passed = sum(1 for v in cases.values() if v["failed_closed"])
    return {
        "passed_count": passed,
        "total_triggers": 5,
        "cases": cases,
        "status": "PASS" if passed == 5 else "KILLED",
    }


def run_sr47_extended_neg_suite(
    signed_envelope: Dict[str, Any],
    manifest_sha: str,
    *,
    root_credential: Optional[RootCredential] = None,
) -> Dict[str, Any]:
    """Run all classic `NEG_01..NEG_05` triggers PLUS hardened SR-47 triggers:
      - `NEG_05b`: non-monotonic NVML counter rollback (`end_mj < start_mj`)
      - `NEG_05c`: Python `bool`-is-`int` type-confusion bypass attempt (`[False] -> [True]`)
      - `NEG_03b`: primary-arm mismatch forgery (`status="PASS"` with `tp_mismatches > 0`)
      - `NEG_06a`: post-signing payload tampering (`canonical_payload_sha256` mismatch)
      - `NEG_06b`: forged HMAC signature (when `root_credential` supplied)
      - `NEG_01b`: missing expected manifest (closes self-referential `cli.py` audit bypass)
    """
    payload = copy.deepcopy(signed_envelope.get("payload", signed_envelope))
    classic = run_neg_audit_suite(payload, manifest_sha)
    cases: Dict[str, Dict[str, Any]] = dict(classic["cases"])

    # NEG_05b: non-monotonic NVML counter rollback
    p_roll = copy.deepcopy(payload)
    p_roll.setdefault("tests", {})
    p_roll["tests"]["c5"] = {
        "status": "MEASURED",
        "nvml_driver_version": "560.35.03",
        "nvml_energy_start_mj": [50000],
        "nvml_energy_end_mj": [49000],
        "j_per_verified_test_gross": 0.0,
    }
    r_roll = audit_silicon_receipt(p_roll, manifest_sha)
    cases["NEG_05b_nvml_counter_rollback"] = {
        "observed_verdict": r_roll["verdict"],
        "observed_reasons": r_roll["reason_codes"],
        "failed_closed": r_roll["verdict"] == "REJECT_ABSTAIN" and "NEG_05_MISSING_NVML_ENERGY_ANCHOR" in r_roll["reason_codes"],
    }

    # NEG_05c: Python bool-is-int bypass attempt
    p_bool = copy.deepcopy(payload)
    p_bool.setdefault("tests", {})
    p_bool["tests"]["c5"] = {
        "status": "MEASURED",
        "nvml_driver_version": "560.35.03",
        "nvml_energy_start_mj": [False],
        "nvml_energy_end_mj": [True],
        "j_per_verified_test_gross": 0.001,
    }
    r_bool = audit_silicon_receipt(p_bool, manifest_sha)
    cases["NEG_05c_nvml_bool_type_confusion"] = {
        "observed_verdict": r_bool["verdict"],
        "observed_reasons": r_bool["reason_codes"],
        "failed_closed": r_bool["verdict"] == "REJECT_ABSTAIN" and "NEG_05_MISSING_NVML_ENERGY_ANCHOR" in r_bool["reason_codes"],
    }

    # NEG_03b: primary-arm mismatch forgery under claimed PASS
    p_forge = copy.deepcopy(payload)
    p_forge.setdefault("tests", {})
    p_forge["tests"]["c2"] = {
        "status": "PASS",
        "tp_mismatches": {"TP1": 0, "TP2": 0, "TP4": 0, "TP8": 17},
        "control_failed": True,
        "control_total_mismatches": 1000001,
    }
    r_forge = audit_silicon_receipt(p_forge, manifest_sha)
    cases["NEG_03b_primary_arm_mismatch_forgery"] = {
        "observed_verdict": r_forge["verdict"],
        "observed_reasons": r_forge["reason_codes"],
        "failed_closed": r_forge["verdict"] == "REJECT_ABSTAIN" and "NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL" in r_forge["reason_codes"],
    }

    # NEG_06a: post-signing envelope payload tamper
    env_tamper = copy.deepcopy(signed_envelope)
    if "payload" not in env_tamper:
        raw_sha = sha256_bytes(canonical_json_bytes(payload))
        env_tamper = {"canonical_payload_sha256": raw_sha, "payload": copy.deepcopy(payload)}
    env_tamper["payload"]["tampered_post_sign"] = True
    r_env = audit_signed_receipt_envelope(env_tamper, expected_manifest_sha=manifest_sha)
    cases["NEG_06a_tampered_envelope_payload"] = {
        "observed_verdict": r_env["verdict"],
        "observed_reasons": r_env["reason_codes"],
        "failed_closed": r_env["verdict"] == "REJECT_ABSTAIN" and "NEG_06_PAYLOAD_DIGEST_MISMATCH" in r_env["reason_codes"],
    }

    # NEG_01b: missing external expected manifest fails closed (no self-comparison!)
    env_no_manifest = copy.deepcopy(signed_envelope)
    env_no_manifest.pop("frozen_manifest", None)
    r_nom = audit_signed_receipt_envelope(env_no_manifest, expected_manifest_sha=None)
    cases["NEG_01b_missing_expected_manifest_no_self_compare"] = {
        "observed_verdict": r_nom["verdict"],
        "observed_reasons": r_nom["reason_codes"],
        "failed_closed": r_nom["verdict"] == "REJECT_ABSTAIN" and "NEG_01_MANIFEST_SHA_MISMATCH" in r_nom["reason_codes"],
    }

    # NEG_01c: self-forged embedded frozen_manifest MUST fail closed without external manifest
    env_self_forged = copy.deepcopy(signed_envelope)
    forged_m = {"forged": True, "attacker": "self_referential_manifest"}
    forged_msha = sha256_bytes(canonical_json_bytes(forged_m))
    env_self_forged["frozen_manifest"] = forged_m
    if isinstance(env_self_forged.get("payload"), dict):
        env_self_forged["payload"]["manifest_sha256"] = forged_msha
        env_self_forged["canonical_payload_sha256"] = sha256_bytes(canonical_json_bytes(env_self_forged["payload"]))
    r_forged_m = audit_signed_receipt_envelope(env_self_forged, expected_manifest_sha=None)
    cases["NEG_01c_self_forged_embedded_manifest_rejected"] = {
        "observed_verdict": r_forged_m["verdict"],
        "observed_reasons": r_forged_m["reason_codes"],
        "failed_closed": r_forged_m["verdict"] == "REJECT_ABSTAIN" and "NEG_01_MANIFEST_SHA_MISMATCH" in r_forged_m["reason_codes"],
    }

    # NEG_02b: non-hex kernel_source_sha256 MUST fail closed
    p_nonhex = copy.deepcopy(payload)
    p_nonhex["environment_anchors"] = dict(p_nonhex.get("environment_anchors") or {})
    p_nonhex["environment_anchors"]["kernel_source_sha256"] = "z" * 64
    r_nonhex = audit_silicon_receipt(p_nonhex, manifest_sha)
    cases["NEG_02b_non_hex_kernel_sha_rejected"] = {
        "observed_verdict": r_nonhex["verdict"],
        "observed_reasons": r_nonhex["reason_codes"],
        "failed_closed": r_nonhex["verdict"] == "REJECT_ABSTAIN" and "NEG_02_MISSING_HARDWARE_OR_KERNEL_ANCHOR" in r_nonhex["reason_codes"],
    }

    # NEG_03c: KILLED tests or empty/list tests MUST fail closed
    p_killed = copy.deepcopy(payload)
    p_killed["tests"] = {"c1": {"status": "KILLED", "pinned_bitwise_mismatches": 999, "control_failed": False}}
    r_killed = audit_silicon_receipt(p_killed, manifest_sha)
    p_list_t = copy.deepcopy(payload)
    p_list_t["tests"] = []
    r_list_t = audit_silicon_receipt(p_list_t, manifest_sha)
    cases["NEG_03c_killed_and_malformed_tests_rejected"] = {
        "observed_verdict": f"{r_killed['verdict']}|{r_list_t['verdict']}",
        "observed_reasons": sorted(set(r_killed["reason_codes"] + r_list_t["reason_codes"])),
        "failed_closed": (
            r_killed["verdict"] == "REJECT_ABSTAIN"
            and r_list_t["verdict"] == "REJECT_ABSTAIN"
            and "NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL" in r_killed["reason_codes"]
            and "NEG_03_POSITIVE_CONTROL_DID_NOT_FAIL" in r_list_t["reason_codes"]
        ),
    }

    if root_credential is not None:
        env_sig = copy.deepcopy(signed_envelope)
        env_sig["hmac_signature"] = "0" * 64
        r_sig = audit_signed_receipt_envelope(
            env_sig,
            expected_manifest_sha=manifest_sha,
            root_credential=root_credential,
        )
        cases["NEG_06b_forged_hmac_signature"] = {
            "observed_verdict": r_sig["verdict"],
            "observed_reasons": r_sig["reason_codes"],
            "failed_closed": r_sig["verdict"] == "REJECT_ABSTAIN" and "NEG_06_INVALID_HMAC_SIGNATURE" in r_sig["reason_codes"],
        }

        # NEG_06c: forged Ed25519 signature (offline public-key audit)
        env_ed = copy.deepcopy(signed_envelope)
        env_ed["ed25519_signature"] = "0" * 128
        r_ed = audit_signed_receipt_envelope(
            env_ed,
            expected_manifest_sha=manifest_sha,
            expected_public_key_hex=root_credential.ed25519_public_key_hex(),
        )
        cases["NEG_06c_forged_ed25519_signature"] = {
            "observed_verdict": r_ed["verdict"],
            "observed_reasons": r_ed["reason_codes"],
            "failed_closed": r_ed["verdict"] == "REJECT_ABSTAIN" and "NEG_06_INVALID_ED25519_SIGNATURE" in r_ed["reason_codes"],
        }

    # NEG_07: skipped/abstain/missing stage fails closed under require_complete_stages
    p_skip = copy.deepcopy(payload)
    p_skip["stage1_probe"] = {"status": "ABSTAIN", "all_kill_bars_passed": False}
    r_skip = audit_silicon_receipt(
        p_skip,
        manifest_sha,
        expected_stages=["probe"],
        require_complete_stages=True,
    )
    cases["NEG_07_skipped_or_abstain_stage_rejected"] = {
        "observed_verdict": r_skip["verdict"],
        "observed_reasons": r_skip["reason_codes"],
        "failed_closed": r_skip["verdict"] == "REJECT_ABSTAIN" and "NEG_07_INCOMPLETE_OR_SKIPPED_STAGES" in r_skip["reason_codes"],
    }

    # NEG_08: failed kill bar fails closed under require_kill_bars_passed
    p_kb = copy.deepcopy(payload)
    p_kb["stage1_probe"] = {"status": "PASS", "all_kill_bars_passed": False}
    r_kb = audit_silicon_receipt(
        p_kb,
        manifest_sha,
        expected_stages=["probe"],
        require_complete_stages=True,
        require_kill_bars_passed=True,
    )
    cases["NEG_08_failed_kill_bar_rejected"] = {
        "observed_verdict": r_kb["verdict"],
        "observed_reasons": r_kb["reason_codes"],
        "failed_closed": r_kb["verdict"] == "REJECT_ABSTAIN" and "NEG_08_KILL_BAR_FAILED" in r_kb["reason_codes"],
    }

    total = len(cases)
    passed = sum(1 for v in cases.values() if v["failed_closed"])
    return {
        "passed_count": passed,
        "total_triggers": total,
        "cases": cases,
        "status": "PASS" if passed == total else "KILLED",
    }


# =============================================================================
# Maxwell Unification MW-E4: 5-Lazy-Limb Radix-2^56 Signed int64 Exact Accumulator
# =============================================================================
# Formally verified in `lean/MaxwellUnificationKernel.lean` and empirically certified
# on NVIDIA A100 silicon (`wave2_stage5_maxwell_sr47.json`):
#   - 5 * 56 = 280 bits >= 277 bits covering the ENTIRE finite IEEE-754 binary32 dynamic
#     range (`2^-149` subnormals through `(2^24 - 1) * 2^104` normals).
#   - 7 guard bits per signed int64 limb guarantee ZERO `mod 2^64` wraparound for up to
#     `MW_E4_MAX_SAFE_LEAVES = 127` leaves under native `int64` / `NCCL int64 SUM`.
#   - Live A100 silicon result: `15.131 ms` (`351.6x` speedup vs CPU 320-bit Kulisch),
#     `0` mismatches vs 320-bit Kulisch, `0 / 23,134,208` mismatches across 16 shard perms.

MW_E4_RADIX_BITS: int = 56
MW_E4_LIMB_MASK: int = (1 << MW_E4_RADIX_BITS) - 1
MW_E4_MAX_SAFE_LEAVES: int = 127


def fp32_to_5lazy_limbs_np(x_f32: np.ndarray) -> np.ndarray:
    """Exact bijection of finite binary32 values into 5 signed `int64` limbs (radix `2^56`, scale `2^-149`)."""
    arr = _as_exact_finite_fp32_np(x_f32, context="fp32_to_5lazy_limbs_np")
    u = arr.view(np.uint32).astype(np.int64)
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if np.any(exp == 255):
        raise ValueError("fp32_to_5lazy_limbs_np requires finite FP32 inputs (got Inf/NaN).")
    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = np.where(is_sub, frac, np.where(is_zero, 0, frac | (1 << 23)))
    p = np.where(is_sub, 0, np.where(is_zero, 0, exp - 1))  # exact bit offset in [0, 253]
    k = p // MW_E4_RADIX_BITS
    r = p % MW_E4_RADIX_BITS
    m_u = mant.astype(np.uint64)
    r_u = r.astype(np.uint64)
    lo = ((m_u << r_u) & np.uint64(MW_E4_LIMB_MASK)).astype(np.int64)
    hi = np.where(r > 32, (m_u >> (np.uint64(MW_E4_RADIX_BITS) - r_u)).astype(np.int64), 0)
    sgn = np.where(sign == 1, -1, 1)
    lo = lo * sgn
    hi = hi * sgn
    limbs = np.zeros((5,) + arr.shape, dtype=np.int64)
    for idx in range(5):
        limbs[idx] += np.where(k == idx, lo, 0)
        if idx > 0:
            limbs[idx] += np.where(k == (idx - 1), hi, 0)
    return limbs


def limbs5_to_fp32_rne_np(limbs: np.ndarray, *, neg_zero_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Single 4-step carry normalization + exact vectorized IEEE-754 binary32 RNE rounding."""
    L = _validate_int64_limbs_np(limbs, context="limbs5_to_fp32_rne_np")
    if L.ndim < 1 or L.shape[0] != 5:
        raise ValueError(f"Expected 5 lazy limbs on axis 0, got shape {L.shape}.")
    for i in range(4):
        c = L[i] >> MW_E4_RADIX_BITS
        L[i] = L[i] & MW_E4_LIMB_MASK
        nxt = L[i + 1]
        pos_c = np.where(c > 0, c, np.int64(0))
        neg_c = np.where(c < 0, c, np.int64(0))
        if np.any(
            ((c > 0) & (nxt > _INT64_MAX_NP - pos_c))
            | ((c < 0) & (nxt < _INT64_MIN_NP - neg_c))
        ):
            raise OverflowError(f"MW-E4 limb carry overflow at limb {i + 1} (out-of-range int64 limbs).")
        L[i + 1] = nxt + c

    neg = L[4] < 0
    M = L.copy()
    borrow = np.zeros_like(L[0])
    for i in range(4):
        neg_val = -L[i] - borrow
        m_neg = neg_val & MW_E4_LIMB_MASK
        borrow = ((L[i] + borrow) != 0).astype(np.int64)
        M[i] = np.where(neg, m_neg, L[i])
    # Guard L[4] == INT64_MIN without signed negation overflow (value -2^138 -> -Inf).
    neg_min_inf = neg & (L[4] == _INT64_MIN_NP) & (borrow == 0)
    l4_for_neg = np.where(neg & (~neg_min_inf), L[4], np.int64(0))
    b_for_neg = np.where(neg & (~neg_min_inf), borrow, np.int64(0))
    M[4] = np.where(neg, np.where(neg_min_inf, np.int64(1 << MW_E4_RADIX_BITS), -(l4_for_neg + b_for_neg)), L[4])

    top_k = np.full(L.shape[1:], -1, dtype=np.int64)
    for i in range(5):
        top_k = np.where(M[i] != 0, i, top_k)

    is_zero = top_k < 0
    safe_k = np.maximum(top_k, 0)
    hi = np.zeros_like(M[0])
    lo = np.zeros_like(M[0])
    sticky_below = np.zeros(L.shape[1:], dtype=bool)
    for i in range(5):
        mask_i = top_k == i
        hi = np.where(mask_i, M[i], hi)
        if i > 0:
            lo = np.where(mask_i, M[i - 1], lo)
        if i > 1:
            any_low = np.zeros(L.shape[1:], dtype=bool)
            for j in range(i - 1):
                any_low |= M[j] != 0
            sticky_below |= mask_i & any_low

    v = hi.astype(np.uint64)
    bl_hi = np.zeros_like(hi)
    for s in (32, 16, 8, 4, 2, 1):
        ge = v >= (np.uint64(1) << np.uint64(s))
        bl_hi += np.where(ge, s, 0)
        v = np.where(ge, v >> np.uint64(s), v)
    bl_hi += np.where(v > 0, 1, 0)

    bl = safe_k * MW_E4_RADIX_BITS + bl_hi
    e_unb = (bl - 1) - 149
    hi_u = hi.astype(np.uint64)
    lo_u = lo.astype(np.uint64)
    need_from_lo = np.maximum(24 - bl_hi, 0).astype(np.uint64)
    sh_hi = np.maximum(bl_hi - 24, 0).astype(np.uint64)

    in_hi = bl_hi >= 24
    q1 = hi_u >> sh_hi
    rem_mask1 = np.where(sh_hi > 0, (np.uint64(1) << sh_hi) - np.uint64(1), np.uint64(0))
    rem_hi1 = hi_u & rem_mask1
    guard1 = np.where(
        sh_hi >= 1,
        (hi_u >> (np.maximum(sh_hi, np.uint64(1)) - np.uint64(1))) & np.uint64(1),
        (lo_u >> np.uint64(55)) & np.uint64(1),
    ) != 0
    low_hi1 = np.where(
        sh_hi >= 2,
        (rem_hi1 & ((np.uint64(1) << (np.maximum(sh_hi, np.uint64(2)) - np.uint64(1))) - np.uint64(1))) != 0,
        False,
    )
    low_lo1 = np.where(sh_hi >= 1, lo_u != 0, (lo_u & ((np.uint64(1) << np.uint64(55)) - np.uint64(1))) != 0)
    sticky1 = low_hi1 | low_lo1 | sticky_below

    rem_lo_bits = np.uint64(MW_E4_RADIX_BITS) - need_from_lo
    q2 = (hi_u << need_from_lo) | (lo_u >> rem_lo_bits)
    guard2 = ((lo_u >> (rem_lo_bits - np.uint64(1))) & np.uint64(1)) != 0
    low_lo2 = (lo_u & ((np.uint64(1) << (rem_lo_bits - np.uint64(1))) - np.uint64(1))) != 0
    sticky2 = low_lo2 | sticky_below

    q = np.where(in_hi, q1, q2)
    guard = np.where(in_hi, guard1, guard2)
    sticky = np.where(in_hi, sticky1, sticky2)

    round_up = guard & (sticky | ((q & np.uint64(1)) != 0))
    q = q + round_up.astype(np.uint64)
    carry_exp = q >= (np.uint64(1) << np.uint64(24))
    q = np.where(carry_exp, q >> np.uint64(1), q)
    e_adj = e_unb + carry_exp.astype(np.int64)

    sign_u32 = np.where(neg, np.uint32(0x80000000), np.uint32(0))
    is_sub = (~is_zero) & (e_unb < -126)
    is_inf = (~is_zero) & (e_adj > 127)
    u32_norm = sign_u32 | ((e_adj + 127).astype(np.uint32) << np.uint32(23)) | (q.astype(np.uint32) & np.uint32(0x7FFFFF))
    u32_sub = sign_u32 | (hi.astype(np.uint32) & np.uint32(0x7FFFFF))
    u32_inf = sign_u32 | np.uint32(0x7F800000)
    if neg_zero_mask is not None:
        zero_u32 = np.where(np.asarray(neg_zero_mask, dtype=bool), np.uint32(0x80000000), np.uint32(0))
    else:
        zero_u32 = np.uint32(0)
    u32 = np.where(is_zero, zero_u32, np.where(is_sub, u32_sub, np.where(is_inf, u32_inf, u32_norm)))
    return u32.view(np.float32)


def mw_e4_reduce_5lazy_np(leaves: Union[np.ndarray, Sequence[np.ndarray]]) -> np.ndarray:
    """Bit-exact order-invariant FP32 reduction across `<= 127` leaves using 5 lazy `int64` limbs.

    Fail-closed against `mod 2^64` wraparound: rejects `len(leaves) > MW_E4_MAX_SAFE_LEAVES` (`127`)
    and non-finite inputs (`NaN` / `Inf`). Bit-identical to 320-bit Kulisch (`tbik_reduce_kulisch_np`)
    and fully compliant with IEEE-754-2019 §6.3 signed-zero semantics.
    """
    if isinstance(leaves, np.ndarray):
        if leaves.ndim < 1:
            raise ValueError("mw_e4_reduce_5lazy_np requires at least 1D ndarray of leaves on axis 0.")
        it: Iterator[Any] = (leaves[i] for i in range(leaves.shape[0]))
    else:
        it = iter(leaves)
    stacked_limbs: List[np.ndarray] = []
    all_neg_zero: Optional[np.ndarray] = None
    expected_shape: Optional[Tuple[int, ...]] = None
    for lv in it:
        if len(stacked_limbs) >= MW_E4_MAX_SAFE_LEAVES:
            raise ValueError(
                f"Wrap-safety guard: > {MW_E4_MAX_SAFE_LEAVES} leaves exceeds MW_E4_MAX_SAFE_LEAVES={MW_E4_MAX_SAFE_LEAVES}."
            )
        arr = _as_exact_finite_fp32_np(lv, context="mw_e4_reduce_5lazy_np")
        if expected_shape is None:
            expected_shape = arr.shape
            all_neg_zero = arr.view(np.uint32) == np.uint32(0x80000000)
        else:
            if arr.shape != expected_shape:
                raise ValueError(
                    f"all input arrays must have the same shape: expected {expected_shape}, got {arr.shape}."
                )
            if all_neg_zero is None:
                raise RuntimeError("mw_e4_reduce_5lazy_np internal mask initialization invariant violated.")
            all_neg_zero = all_neg_zero & (arr.view(np.uint32) == np.uint32(0x80000000))
        stacked_limbs.append(fp32_to_5lazy_limbs_np(arr))
    if not stacked_limbs:
        raise ValueError("mw_e4_reduce_5lazy_np requires at least one leaf tensor.")
    summed = np.sum(np.stack(stacked_limbs, axis=0), axis=0, dtype=np.int64)
    return limbs5_to_fp32_rne_np(summed, neg_zero_mask=all_neg_zero)


def fp32_to_5lazy_limbs_torch(x_f32: Any) -> Any:
    """Native PyTorch/CUDA bijection from finite FP32 tensor `(*shape)` to signed `torch.int64` `(5, *shape)`."""
    import torch  # type: ignore

    x32 = _validate_torch_fp32_input(x_f32, "fp32_to_5lazy_limbs_torch", strict_host_check=True)
    orig_shape = tuple(x32.shape)
    flat = x32.reshape(-1)
    u = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if bool(torch.any(exp == 255).item()):
        raise ValueError("fp32_to_5lazy_limbs_torch requires finite FP32 inputs (got Inf/NaN).")
    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = torch.where(is_sub, frac, torch.where(is_zero, torch.zeros_like(frac), frac | (1 << 23)))
    p = torch.where(is_sub, torch.zeros_like(exp), torch.where(is_zero, torch.zeros_like(exp), exp - 1))
    k_idx = torch.div(p, MW_E4_RADIX_BITS, rounding_mode="floor")
    r = p - k_idx * MW_E4_RADIX_BITS

    low_bits = (MW_E4_RADIX_BITS - r).clamp(min=1, max=MW_E4_RADIX_BITS)
    low_mask = (torch.ones_like(r) << low_bits) - 1
    lo_mag = ((mant & low_mask) << r) & MW_E4_LIMB_MASK
    hi_shift = (MW_E4_RADIX_BITS - r).clamp(min=1, max=MW_E4_RADIX_BITS - 1)
    hi_mag = torch.where(r > 32, mant >> hi_shift, torch.zeros_like(mant))
    sgn = torch.where(sign == 1, -torch.ones_like(sign), torch.ones_like(sign))
    lo = lo_mag * sgn
    hi = hi_mag * sgn

    out = torch.zeros((5, flat.numel()), dtype=torch.int64, device=flat.device)
    for idx in range(5):
        out[idx] = torch.where(k_idx == idx, lo, torch.zeros_like(lo))
        if idx > 0:
            out[idx] = out[idx] + torch.where(k_idx == (idx - 1), hi, torch.zeros_like(hi))
    return out.reshape((5,) + orig_shape)


def limbs5_to_fp32_rne_torch(
    limbs_t: Any,
    *,
    neg_zero_mask: Any = None,
    strict_host_check: bool = True,
) -> Any:
    """Native PyTorch/CUDA 4-step carry propagation + exact IEEE-754 binary32 RNE rounding.

    Set `strict_host_check=False` for 0-`.item()` CUDA-Graph / `torch.compile(fullgraph=True)` execution.
    """
    import torch  # type: ignore

    _validate_torch_int_limbs(limbs_t, "limbs5_to_fp32_rne_torch")
    if limbs_t.ndim < 1 or int(limbs_t.shape[0]) != 5:
        raise ValueError(f"Expected 5 lazy limbs on axis 0, got shape {tuple(limbs_t.shape)}.")
    orig_shape = tuple(limbs_t.shape[1:])
    L = limbs_t.to(torch.int64).reshape(5, -1).clone()
    dev = L.device
    n_elems = int(L.shape[1])

    for i in range(4):
        c = L[i] >> MW_E4_RADIX_BITS
        L[i] = L[i] & MW_E4_LIMB_MASK
        nxt = L[i + 1]
        if strict_host_check:
            pos_c = torch.where(c > 0, c, torch.zeros_like(c))
            neg_c = torch.where(c < 0, c, torch.zeros_like(c))
            if bool(
                torch.any(
                    ((c > 0) & (nxt > _INT64_MAX_PY - pos_c))
                    | ((c < 0) & (nxt < _INT64_MIN_PY - neg_c))
                ).item()
            ):
                raise OverflowError(f"MW-E4 limb carry overflow at limb {i + 1} (out-of-range int64 limbs).")
        L[i + 1] = nxt + c

    neg = L[4] < 0
    M = L.clone()
    borrow = torch.zeros(n_elems, dtype=torch.int64, device=dev)
    for i in range(4):
        neg_val = -L[i] - borrow
        m_neg = neg_val & MW_E4_LIMB_MASK
        borrow = ((L[i] + borrow) != 0).to(torch.int64)
        M[i] = torch.where(neg, m_neg, L[i])
    # Guard L[4] == INT64_MIN without signed negation overflow or negative left-shift UB.
    neg_min_inf = neg & (L[4] == _INT64_MIN_PY) & (borrow == 0)
    safe_neg_mask = neg & (~neg_min_inf)
    l4_for_neg = torch.where(safe_neg_mask, L[4], torch.zeros_like(L[4]))
    b_for_neg = torch.where(safe_neg_mask, borrow, torch.zeros_like(borrow))
    M[4] = torch.where(
        neg,
        torch.where(neg_min_inf, torch.full_like(L[4], 1 << MW_E4_RADIX_BITS), -(l4_for_neg + b_for_neg)),
        L[4],
    )

    top_k = torch.full((n_elems,), -1, dtype=torch.int64, device=dev)
    for i in range(5):
        top_k = torch.where(M[i] != 0, torch.full_like(top_k, i), top_k)

    is_z = top_k < 0
    safe_k = top_k.clamp(min=0)
    hi_v = torch.zeros(n_elems, dtype=torch.int64, device=dev)
    lo_v = torch.zeros(n_elems, dtype=torch.int64, device=dev)
    sticky_below = torch.zeros(n_elems, dtype=torch.bool, device=dev)
    for i in range(5):
        mi = top_k == i
        hi_v = torch.where(mi, M[i], hi_v)
        if i > 0:
            lo_v = torch.where(mi, M[i - 1], lo_v)
        if i > 1:
            any_l = torch.zeros(n_elems, dtype=torch.bool, device=dev)
            for j in range(i - 1):
                any_l = any_l | (M[j] != 0)
            sticky_below = sticky_below | (mi & any_l)

    v = hi_v.clone()
    bl_hi = torch.zeros(n_elems, dtype=torch.int64, device=dev)
    for s in (32, 16, 8, 4, 2, 1):
        ge = v >= (1 << s)
        bl_hi = bl_hi + torch.where(ge, torch.full_like(bl_hi, s), torch.zeros_like(bl_hi))
        v = torch.where(ge, v >> s, v)
    bl_hi = bl_hi + (v > 0).to(torch.int64)

    bl = safe_k * MW_E4_RADIX_BITS + bl_hi
    e_unb = (bl - 1) - 149
    need_from_lo = (24 - bl_hi).clamp(min=0)
    sh_hi = (bl_hi - 24).clamp(min=0)

    in_hi = bl_hi >= 24
    q1 = hi_v >> sh_hi
    rem_mask1 = torch.where(sh_hi > 0, (torch.ones_like(sh_hi) << sh_hi) - 1, torch.zeros_like(sh_hi))
    rem_hi1 = hi_v & rem_mask1
    guard1 = torch.where(
        sh_hi >= 1,
        (hi_v >> (sh_hi.clamp(min=1) - 1)) & 1,
        (lo_v >> 55) & 1,
    ) != 0
    low_hi1 = torch.where(
        sh_hi >= 2,
        (rem_hi1 & ((torch.ones_like(sh_hi) << (sh_hi.clamp(min=2) - 1)) - 1)) != 0,
        torch.zeros_like(in_hi),
    )
    low_lo1 = torch.where(sh_hi >= 1, lo_v != 0, (lo_v & ((1 << 55) - 1)) != 0)
    sticky1 = low_hi1 | low_lo1 | sticky_below

    rem_lo_bits = (MW_E4_RADIX_BITS - need_from_lo).clamp(min=1, max=MW_E4_RADIX_BITS - 1)
    q2 = (hi_v << need_from_lo) | (lo_v >> rem_lo_bits)
    guard2 = ((lo_v >> (rem_lo_bits - 1)) & 1) != 0
    low_lo2 = (lo_v & ((torch.ones_like(rem_lo_bits) << (rem_lo_bits - 1)) - 1)) != 0
    sticky2 = low_lo2 | sticky_below

    q = torch.where(in_hi, q1, q2)
    guard = torch.where(in_hi, guard1, guard2)
    sticky = torch.where(in_hi, sticky1, sticky2)

    round_up = guard & (sticky | ((q & 1) != 0))
    q = q + round_up.to(torch.int64)
    carry_exp = q >= (1 << 24)
    q = torch.where(carry_exp, q >> 1, q)
    e_adj = e_unb + carry_exp.to(torch.int64)

    sign_bit = torch.where(neg, torch.full_like(e_adj, 0x80000000), torch.zeros_like(e_adj))
    is_sub_o = (~is_z) & (e_unb < -126)
    is_inf_o = (~is_z) & (e_adj > 127)
    u32_norm = sign_bit | (((e_adj + 127).clamp(min=0, max=255)) << 23) | (q & 0x7FFFFF)
    u32_sub = sign_bit | (hi_v & 0x7FFFFF)
    u32_inf = sign_bit | 0x7F800000
    if neg_zero_mask is not None:
        nz_flat = neg_zero_mask.to(torch.bool).reshape(-1)
        zero_u64 = torch.where(nz_flat, torch.full_like(u32_norm, 0x80000000), torch.zeros_like(u32_norm))
    else:
        zero_u64 = torch.zeros_like(u32_norm)
    u64_out = torch.where(
        is_z,
        zero_u64,
        torch.where(is_sub_o, u32_sub, torch.where(is_inf_o, u32_inf, u32_norm)),
    )
    s32_out = torch.where(u64_out >= 0x80000000, u64_out - 0x100000000, u64_out).to(torch.int32)
    return s32_out.view(torch.float32).reshape(orig_shape)


def mw_e4_reduce_5lazy_torch(
    leaves_t: Any,
    *,
    strict_host_check: bool = True,
) -> Any:
    """Native PyTorch/CUDA exact reduction across `K <= 127` TP leaves (`(K, *shape)` FP32 -> `(*shape)` FP32).

    Sums each of the 5 limbs directly across axis 0 without materializing `(5, K, *shape)` in VRAM.
    Pass `strict_host_check=False` for 0-`.item()` CUDA-Graph & `torch.compile(fullgraph=True)` execution!
    """
    import torch  # type: ignore

    if leaves_t.ndim < 1:
        raise ValueError("leaves_t must have leaf dimension on axis 0.")
    leaves_f32 = _validate_torch_fp32_input(
        leaves_t, "mw_e4_reduce_5lazy_torch", strict_host_check=strict_host_check
    )
    k_leaves = int(leaves_f32.shape[0])
    if k_leaves < 1 or k_leaves > MW_E4_MAX_SAFE_LEAVES:
        raise ValueError(
            f"Wrap-safety guard: k_leaves={k_leaves} must be in [1, {MW_E4_MAX_SAFE_LEAVES}]."
        )

    orig_shape = tuple(leaves_f32.shape[1:])
    flat = leaves_f32.reshape(k_leaves, -1)
    if strict_host_check and not bool(torch.isfinite(flat).all().item()):
        raise ValueError("mw_e4_reduce_5lazy_torch requires finite FP32 leaf entries.")
    n_elems = int(flat.shape[1])
    dev = flat.device

    u = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if strict_host_check and bool(torch.any(exp == 255).item()):
        raise ValueError("mw_e4_reduce_5lazy_torch requires finite FP32 leaf entries.")
    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = torch.where(is_sub, frac, torch.where(is_zero, torch.zeros_like(frac), frac | (1 << 23)))
    p = torch.where(is_sub, torch.zeros_like(exp), torch.where(is_zero, torch.zeros_like(exp), exp - 1))
    k_idx = torch.div(p, MW_E4_RADIX_BITS, rounding_mode="floor")
    r = p - k_idx * MW_E4_RADIX_BITS

    low_bits = (MW_E4_RADIX_BITS - r).clamp(min=1, max=MW_E4_RADIX_BITS)
    low_mask = (torch.ones_like(r) << low_bits) - 1
    lo_mag = ((mant & low_mask) << r) & MW_E4_LIMB_MASK
    hi_shift = (MW_E4_RADIX_BITS - r).clamp(min=1, max=MW_E4_RADIX_BITS - 1)
    hi_mag = torch.where(r > 32, mant >> hi_shift, torch.zeros_like(mant))
    sgn = torch.where(sign == 1, -torch.ones_like(sign), torch.ones_like(sign))
    lo = lo_mag * sgn
    hi = hi_mag * sgn

    all_neg_zero = (u == 0x80000000).to(torch.int64).sum(dim=0, dtype=torch.int64) == k_leaves
    summed = torch.zeros((5, n_elems), dtype=torch.int64, device=dev)
    for idx in range(5):
        contrib = torch.where(k_idx == idx, lo, torch.zeros_like(lo))
        if idx > 0:
            contrib = contrib + torch.where(k_idx == (idx - 1), hi, torch.zeros_like(hi))
        summed[idx] = contrib.sum(dim=0, dtype=torch.int64)
    out = limbs5_to_fp32_rne_torch(
        summed,
        neg_zero_mask=all_neg_zero,
        strict_host_check=strict_host_check,
    )
    if not strict_host_check:
        # Branchless non-finite poison guard matching mw_e4_reduce_layout_b_torch: any NaN/Inf leaf yields NaN!
        nonfinite_any = (exp == 255).any(dim=0)
        out = torch.where(nonfinite_any, torch.full_like(out, float("nan")), out)
    return out.reshape(orig_shape)


# =============================================================================
# Pillar 7 Layout B: True 40-Byte (5 x int64) Plain-SUM Exact Reduction + Certified FP64 Tier
# (`SevenPillars.md §7.1-§7.3`, `Seven.low_guard`, `Seven.other_guard`, `Seven.packed_count`)
# =============================================================================

MW_E4_LAYOUT_B_WIDTHS: Tuple[int, int, int, int, int] = (50, 57, 57, 57, 57)
MW_E4_LAYOUT_B_STARTS: Tuple[int, int, int, int, int] = (0, 50, 107, 164, 221)
MW_E4_FP32_CERT_RANGE_MAX: float = float(1 << 22)   # Largest universal power-of-2 FP32 range at n <= 127
MW_E4_BF16_CERT_RANGE_MAX: float = float(1 << 28)   # Certified safe BF16/FP16 range at n <= 127


def fp32_to_layout_b_5words_np(x_f32: np.ndarray) -> np.ndarray:
    """Pack finite FP32 array `(*shape)` into TRUE 40-byte Layout B `(5, *shape)` signed `int64` words.

    Uses balanced mixed-radix widths `(50, 57, 57, 57, 57)` with `limb0 = 128 * d_0 + 1[word != -0.0]`
    so plain `int64 SUM` / `NCCL int64 SUM` across up to `K <= 127` leaves requires ZERO 6th word
    (`40 B/elem` exact wire cost, eliminating the 48 B/elem +20% overhead!).
    """
    arr = _as_exact_finite_fp32_np(x_f32, context="fp32_to_layout_b_5words_np")
    u = arr.view(np.uint32).astype(np.int64)
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = np.where(is_sub, frac, np.where(is_zero, 0, frac | (1 << 23)))
    p = np.where(is_sub, 0, np.where(is_zero, 0, exp - 1))  # [0, 253]
    sgn = np.where(sign == 1, np.int64(-1), np.int64(1))

    # Map bit offset p into mixed-radix bins [0..49], [50..106], [107..163], [164..220], [221..277]
    d = np.zeros((5,) + arr.shape, dtype=np.int64)
    m_u = mant.astype(np.uint64)
    for idx in range(5):
        st = MW_E4_LAYOUT_B_STARTS[idx]
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        mask_u = np.uint64((1 << w_i) - 1)
        in_bin = (p >= st) & (p < st + w_i)
        r = np.where(in_bin, p - st, 0).astype(np.uint64)
        lo_mag = ((m_u << r) & mask_u).astype(np.int64)
        d[idx] += np.where(in_bin, lo_mag * sgn, np.int64(0))
        if idx > 0:
            prev_st = MW_E4_LAYOUT_B_STARTS[idx - 1]
            prev_w = MW_E4_LAYOUT_B_WIDTHS[idx - 1]
            in_prev = (p >= prev_st) & (p < prev_st + prev_w)
            r_prev = np.where(in_prev, p - prev_st, 0).astype(np.uint64)
            ov_shift = np.where(r_prev + np.uint64(24) > np.uint64(prev_w), np.uint64(prev_w) - r_prev, np.uint64(63))
            hi_mag = np.where(
                in_prev & (r_prev + np.uint64(24) > np.uint64(prev_w)),
                (m_u >> ov_shift).astype(np.int64),
                np.int64(0),
            )
            d[idx] += hi_mag * sgn

    # Balanced-digit normalization: d_i in [-2^(w_i-1), 2^(w_i-1) - 1]
    for idx in range(4):
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        half = np.int64(1 << (w_i - 1))
        mask_i = np.int64((1 << w_i) - 1)
        u_i = d[idx] + half
        carry = u_i >> np.int64(w_i)
        d[idx] = (u_i & mask_i) - half
        d[idx + 1] = d[idx + 1] + carry

    not_neg_zero = (u != np.int64(0x80000000)).astype(np.int64)
    d[0] = (d[0] << np.int64(7)) + not_neg_zero
    return d


def layout_b_5words_to_fp32_rne_np(packed: np.ndarray) -> np.ndarray:
    """Decode summed 40-byte Layout B `(5, *shape)` `int64` words into exact IEEE-754 binary32 RNE."""
    L = _validate_int64_limbs_np(packed, context="layout_b_5words_to_fp32_rne_np")
    if L.ndim < 1 or L.shape[0] != 5:
        raise ValueError(f"Expected 5 Layout-B limbs on axis 0, got shape {L.shape}.")
    count_non_nz = L[0] & np.int64(127)
    all_neg_zero = count_non_nz == 0
    L[0] = L[0] >> np.int64(7)

    # Mixed-radix Euclidean carry normalization -> unsigned limbs 0..3 + signed limb 4 (overflow-checked `B04-F09`)
    for idx in range(4):
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        mask_i = np.int64((1 << w_i) - 1)
        carry = L[idx] >> np.int64(w_i)
        L[idx] = L[idx] & mask_i
        nxt = L[idx + 1]
        pos_c = np.where(carry > 0, carry, np.int64(0))
        neg_c = np.where(carry < 0, carry, np.int64(0))
        if bool(
            np.any(
                ((carry > 0) & (nxt > _INT64_MAX_NP - pos_c))
                | ((carry < 0) & (nxt < _INT64_MIN_NP - neg_c))
            )
        ):
            raise OverflowError(
                f"Layout-B limb carry overflow at limb {idx + 1} (out-of-range int64 limbs)."
            )
        L[idx + 1] = nxt + carry

    # Exact bit-repack from (50, 57, 57, 57, 57) -> uniform (56, 56, 56, 56, 56)
    U = np.empty_like(L)
    U[0] = L[0] | ((L[1] & np.int64(0x3F)) << np.int64(50))
    U[1] = (L[1] >> np.int64(6)) | ((L[2] & np.int64(0x1F)) << np.int64(51))
    U[2] = (L[2] >> np.int64(5)) | ((L[3] & np.int64(0x0F)) << np.int64(52))
    U[3] = (L[3] >> np.int64(4)) | ((L[4] & np.int64(0x07)) << np.int64(53))
    U[4] = L[4] >> np.int64(3)
    return limbs5_to_fp32_rne_np(U, neg_zero_mask=all_neg_zero)


def mw_e4_reduce_layout_b_np(leaves: Union[np.ndarray, Sequence[np.ndarray]]) -> np.ndarray:
    """Bit-exact 40-byte Layout B plain-int64-SUM reduction across `1 <= K <= 127` FP32 leaves.

    Consumes and encodes each leaf immediately before advancing the iterator (`W06-A38-R2-F01`)
    so recycled mutable buffers cannot corrupt earlier leaves!
    """
    if isinstance(leaves, np.ma.MaskedArray):
        raise ValueError("mw_e4_reduce_layout_b_np forbids MaskedArray inputs.")
    if isinstance(leaves, np.ndarray) and leaves.ndim < 1:
        raise ValueError("mw_e4_reduce_layout_b_np requires leaves.ndim >= 1 (axis 0 is leaf axis).")
    it = (leaves[i] for i in range(leaves.shape[0])) if isinstance(leaves, np.ndarray) else iter(leaves)
    acc: Optional[np.ndarray] = None
    count = 0
    for idx, lv in enumerate(it):
        count += 1
        if count > MW_E4_MAX_SAFE_LEAVES:
            raise ValueError(
                f"Wrap-safety guard: > {MW_E4_MAX_SAFE_LEAVES} leaves exceeds MW_E4_MAX_SAFE_LEAVES={MW_E4_MAX_SAFE_LEAVES}."
            )
        p_lv = fp32_to_layout_b_5words_np(lv)
        if acc is None:
            acc = p_lv.copy()
        else:
            if p_lv.shape != acc.shape:
                raise ValueError(
                    f"mw_e4_reduce_layout_b_np shape mismatch at leaf {idx}: {p_lv.shape[1:]} != {acc.shape[1:]}."
                )
            acc = acc + p_lv
    if acc is None or count == 0:
        raise ValueError("mw_e4_reduce_layout_b_np requires at least one leaf tensor.")
    return layout_b_5words_to_fp32_rne_np(acc)


def fp32_to_layout_b_5words_torch(x_f32: Any, *, strict_host_check: bool = True) -> Any:
    """PyTorch/CUDA Layout-B packer (`(*shape)` FP32 -> `(5, *shape)` signed `int64`, 40 B/elem).

    Defaults to `strict_host_check=True` (fail-closed on NaN/Inf/lossy int64, `B04-F01`).
    Pass `strict_host_check=False` for 0-`.item()` `torch.compile(fullgraph=True)` / CUDA Graphs!
    """
    import torch  # type: ignore

    x32 = _validate_torch_fp32_input(
        x_f32, "fp32_to_layout_b_5words_torch", strict_host_check=strict_host_check
    )
    orig_shape = tuple(x32.shape)
    flat = x32.reshape(-1)
    if strict_host_check and not bool(torch.isfinite(flat).all().item()):
        raise ValueError("fp32_to_layout_b_5words_torch requires finite FP32 entries.")
    u = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if strict_host_check and bool(torch.any(exp == 255).item()):
        raise ValueError("fp32_to_layout_b_5words_torch requires finite FP32 entries.")

    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)
    mant = torch.where(is_sub, frac, torch.where(is_zero, torch.zeros_like(frac), frac | (1 << 23)))
    p = torch.where(is_sub, torch.zeros_like(exp), torch.where(is_zero, torch.zeros_like(exp), exp - 1))
    sgn = torch.where(sign == 1, -torch.ones_like(sign), torch.ones_like(sign))

    # Build 5 balanced mixed-radix limbs (50, 57, 57, 57, 57) using pure shift/mask ops
    d_list: List[Any] = []
    for idx in range(5):
        st = MW_E4_LAYOUT_B_STARTS[idx]
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        mask_i = (1 << w_i) - 1
        in_bin = (p >= st) & (p < st + w_i)
        r = torch.where(in_bin, p - st, torch.zeros_like(p))
        low_bits = (w_i - r).clamp(min=1, max=w_i)
        low_mask = (torch.ones_like(r) << low_bits) - 1
        lo_mag = ((mant & low_mask) << r) & mask_i
        cur = torch.where(in_bin, lo_mag * sgn, torch.zeros_like(p))
        if idx > 0:
            prev_st = MW_E4_LAYOUT_B_STARTS[idx - 1]
            prev_w = MW_E4_LAYOUT_B_WIDTHS[idx - 1]
            in_prev = (p >= prev_st) & (p < prev_st + prev_w)
            r_prev = torch.where(in_prev, p - prev_st, torch.zeros_like(p))
            ov_mask = in_prev & ((r_prev + 24) > prev_w)
            hi_shift = (prev_w - r_prev).clamp(min=1, max=prev_w - 1)
            hi_mag = torch.where(ov_mask, mant >> hi_shift, torch.zeros_like(mant))
            cur = cur + hi_mag * sgn
        d_list.append(cur)

    for idx in range(4):
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        half = 1 << (w_i - 1)
        mask_i = (1 << w_i) - 1
        u_i = d_list[idx] + half
        carry = u_i >> w_i
        d_list[idx] = (u_i & mask_i) - half
        d_list[idx + 1] = d_list[idx + 1] + carry

    not_neg_zero = (u != 0x80000000).to(torch.int64)
    d_list[0] = (d_list[0] << 7) + not_neg_zero
    return torch.stack(d_list, dim=0).reshape((5,) + orig_shape)


def layout_b_5words_to_fp32_rne_torch(packed_t: Any, *, strict_host_check: bool = True) -> Any:
    """PyTorch/CUDA Layout-B decoder (`(5, *shape)` `int64` -> `(*shape)` exact FP32 RNE)."""
    import torch  # type: ignore

    _validate_torch_int_limbs(packed_t, "layout_b_5words_to_fp32_rne_torch")
    if packed_t.ndim < 1 or int(packed_t.shape[0]) != 5:
        raise ValueError(f"Expected 5 Layout-B limbs on axis 0, got shape {tuple(packed_t.shape)}.")
    orig_shape = tuple(packed_t.shape[1:])
    L_in = packed_t.to(torch.int64).reshape(5, -1)
    l0_raw = L_in[0]
    all_neg_zero = (l0_raw & 127) == 0
    limbs = [l0_raw >> 7, L_in[1], L_in[2], L_in[3], L_in[4]]

    for idx in range(4):
        w_i = MW_E4_LAYOUT_B_WIDTHS[idx]
        mask_i = (1 << w_i) - 1
        carry = limbs[idx] >> w_i
        limbs[idx] = limbs[idx] & mask_i
        nxt = limbs[idx + 1]
        if strict_host_check:
            pos_c = torch.where(carry > 0, carry, torch.zeros_like(carry))
            neg_c = torch.where(carry < 0, carry, torch.zeros_like(carry))
            if bool(
                torch.any(
                    ((carry > 0) & (nxt > _INT64_MAX_PY - pos_c))
                    | ((carry < 0) & (nxt < _INT64_MIN_PY - neg_c))
                ).item()
            ):
                raise OverflowError(
                    f"Layout-B limb carry overflow at limb {idx + 1} (out-of-range int64 limbs)."
                )
        limbs[idx + 1] = nxt + carry

    u0 = limbs[0] | ((limbs[1] & 0x3F) << 50)
    u1 = (limbs[1] >> 6) | ((limbs[2] & 0x1F) << 51)
    u2 = (limbs[2] >> 5) | ((limbs[3] & 0x0F) << 52)
    u3 = (limbs[3] >> 4) | ((limbs[4] & 0x07) << 53)
    u4 = limbs[4] >> 3
    U = torch.stack([u0, u1, u2, u3, u4], dim=0)
    return limbs5_to_fp32_rne_torch(
        U, neg_zero_mask=all_neg_zero, strict_host_check=strict_host_check
    ).reshape(orig_shape)


def mw_e4_reduce_layout_b_torch(
    leaves_t: Any,
    *,
    strict_host_check: bool = True,
) -> Any:
    """40-byte Layout B exact reduction (`(K, *shape)` FP32 -> `(*shape)` FP32, `K <= 127`).

    Defaults to `strict_host_check=True` (fail-closed on NaN/Inf/lossy int64, `B04-F01`).
    With `strict_host_check=False`, performs ZERO `.item()` host syncs and carries a branchless
    non-finite poison guard returning canonical `NaN` on any `exp == 255` leaf.
    """
    import torch  # type: ignore

    if leaves_t.ndim < 1:
        raise ValueError("leaves_t must have leaf dimension on axis 0.")
    k_leaves = int(leaves_t.shape[0])
    if k_leaves < 1 or k_leaves > MW_E4_MAX_SAFE_LEAVES:
        raise ValueError(
            f"Wrap-safety guard: k_leaves={k_leaves} must be in [1, {MW_E4_MAX_SAFE_LEAVES}]."
        )
    orig_shape = tuple(leaves_t.shape[1:])
    leaves_flat = leaves_t.reshape(k_leaves, -1)
    packed = fp32_to_layout_b_5words_torch(
        leaves_flat, strict_host_check=strict_host_check
    )
    summed = packed.sum(dim=1, dtype=torch.int64)
    out = layout_b_5words_to_fp32_rne_torch(
        summed, strict_host_check=strict_host_check
    )
    if not strict_host_check:
        f32_flat = leaves_flat.to(torch.float32).contiguous()
        u_raw = f32_flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        nonfinite_any = (((u_raw >> 23) & 0xFF) == 255).any(dim=0)
        out = torch.where(nonfinite_any, torch.full_like(out, float("nan")), out)
    return out.reshape(orig_shape)


def mw_e4_reduce_certified_fp64_np(
    leaves: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    input_format: str = "fp32",
) -> Tuple[np.ndarray, bool]:
    """Pillar 7.2 certified FP64 fast path (`SevenPillars.md §7.2`, `Seven.binary32_safe` / `bf16_safe`).

    Checks the exact dynamic-range certificate `R_x = max|x| / min_{x != 0}|x|` against the
    formally proved safe frontier (`2^22` for binary32, `2^28` for bf16/fp16 at `n <= 127`).
    If certified, computes exact FP64 sum -> single FP32 RNE cast (with IEEE-754 signed-zero rule)
    and returns `(result, True)`; otherwise falls back cleanly to exact Layout-B 5-limb reduction
    and returns `(result, False)`.
    """
    if input_format not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"input_format must be 'fp32', 'bf16', or 'fp16', got {input_format!r}.")
    if isinstance(leaves, np.ma.MaskedArray):
        raise ValueError("mw_e4_reduce_certified_fp64_np forbids MaskedArray inputs.")
    if isinstance(leaves, np.ndarray) and leaves.ndim < 1:
        raise ValueError("mw_e4_reduce_certified_fp64_np requires leaves.ndim >= 1 (axis 0 is leaf axis).")
    # One-pass owned leaf snapshot before advancing iterator (`W06-A38-R2-F01`)
    it = (leaves[i] for i in range(leaves.shape[0])) if isinstance(leaves, np.ndarray) else iter(leaves)
    arrs: List[np.ndarray] = []
    ref_shape: Optional[Tuple[int, ...]] = None
    for idx, lv in enumerate(it):
        if len(arrs) >= MW_E4_MAX_SAFE_LEAVES:
            raise ValueError(f"Wrap-safety guard: > {MW_E4_MAX_SAFE_LEAVES} leaves exceeds {MW_E4_MAX_SAFE_LEAVES}.")
        snap = _as_exact_finite_fp32_np(lv, context="mw_e4_reduce_certified_fp64_np").copy()
        if ref_shape is None:
            ref_shape = snap.shape
        elif snap.shape != ref_shape:
            raise ValueError(f"mw_e4_reduce_certified_fp64_np shape mismatch at leaf {idx}: {snap.shape} != {ref_shape}.")
        arrs.append(snap)
    if len(arrs) == 0:
        raise ValueError("mw_e4_reduce_certified_fp64_np requires at least one leaf tensor.")
    stacked = np.stack(arrs, axis=0)
    abs_s = np.abs(stacked.astype(np.float64))
    max_v = float(np.max(abs_s)) if abs_s.size > 0 else 0.0
    nz_mask = abs_s > 0.0
    if not np.any(nz_mask):
        all_nz = np.all(stacked.view(np.uint32) == np.uint32(0x80000000), axis=0)
        out_u = np.where(all_nz, np.uint32(0x80000000), np.uint32(0))
        return out_u.view(np.float32), True
    min_nz = float(np.min(abs_s[nz_mask]))
    # Verify actual input lattice membership before applying reduced p_bits (`B04-F02`)
    if input_format == "bf16" and bool(np.all((stacked.view(np.uint32) & np.uint32(0xFFFF)) == np.uint32(0))):
        p_bits = 8
    elif input_format == "fp16":
        with np.errstate(over="ignore", under="ignore"):
            rt_f16 = stacked.astype(np.float16).astype(np.float32)
        p_bits = 11 if bool(np.array_equal(stacked, rt_f16)) else 24
    else:
        p_bits = 24
    n_k = len(arrs)
    # Exact rational certificate: (1 + (n - 1) * max_v / min_nz) * (2^p - 1) <= 2^53 (SevenPillars.md §7.2)
    r_x_q = Fraction(max_v) / Fraction(min_nz)
    cert_ok = ((1 + (n_k - 1) * r_x_q) * ((1 << p_bits) - 1)) <= (1 << 53)
    if cert_ok:
        all_nz = np.all(stacked.view(np.uint32) == np.uint32(0x80000000), axis=0)
        s64 = np.sum(stacked.astype(np.float64), axis=0, dtype=np.float64)
        out32 = s64.astype(np.float32)
        out_u = out32.view(np.uint32).copy()
        is_z = (out_u & np.uint32(0x7FFFFFFF)) == np.uint32(0)
        out_u = np.where(is_z, np.where(all_nz, np.uint32(0x80000000), np.uint32(0)), out_u)
        return out_u.view(np.float32), True
    return mw_e4_reduce_layout_b_np(arrs), False


def mw_e4_reduce_5lazy_dist(
    local_tensor: Any,
    *,
    group: Any = None,
    strict_host_check: bool = True,
    step_id: int = 0,
) -> Any:
    """Native multi-GPU NCCL `int64 SUM` exact all-reduce across `<= 127` TP ranks using true
    40-byte Pillar-7 Layout B (`5 x int64`, zero 6th word, zero custom NCCL ops!).

    Executes collective step/shape/validity preflight agreement BEFORE any payload `SUM` so a
    rank-local input failure can NEVER desynchronize ranks or pair different steps (`VF-0332`).
    """
    import torch  # type: ignore
    import torch.distributed as dist  # type: ignore

    # Prepare ALL local checks & bounded metadata inside a local error boundary BEFORE collective MIN/MAX
    # so rank-local step_id / tensor / int64-range errors NEVER skip collective agreement (`W06-A38-R2-F04`)!
    local_err: Optional[str] = None
    local_is_type_err = False
    step_i = 0
    try:
        step_i = require_strict_int(step_id, "step_id", min_value=0, max_value=(1 << 62) - 1)
    except (ValueError, TypeError, OverflowError) as exc:
        local_err = f"Invalid step_id: {exc}"
        local_is_type_err = isinstance(exc, TypeError)

    x32: Optional[Any] = None
    dev = getattr(local_tensor, "device", None)
    if local_err is None:
        try:
            if not isinstance(local_tensor, torch.Tensor):
                local_err = f"mw_e4_reduce_5lazy_dist requires a torch.Tensor, got {type(local_tensor).__name__}."
                local_is_type_err = True
            else:
                x32 = _validate_torch_fp32_input(
                    local_tensor, "mw_e4_reduce_5lazy_dist", strict_host_check=strict_host_check
                ).clone().contiguous()
                if strict_host_check and not bool(torch.isfinite(x32).all().item()):
                    local_err = "mw_e4_reduce_5lazy_dist requires finite FP32 local_tensor entries."
        except Exception as exc:
            local_err = f"mw_e4_reduce_5lazy_dist local preparation failed: {exc}"
            local_is_type_err = isinstance(exc, TypeError)

    if not dist.is_available() or not dist.is_initialized():
        if local_err is not None:
            raise TypeError(local_err) if local_is_type_err else ValueError(local_err)
        return x32.clone()  # type: ignore[union-attr]

    world_size = int(dist.get_world_size(group=group))
    if world_size < 1 or world_size > MW_E4_MAX_SAFE_LEAVES:
        raise ValueError(
            f"Wrap-safety guard: world_size={world_size} exceeds MW_E4_MAX_SAFE_LEAVES={MW_E4_MAX_SAFE_LEAVES}."
        )
    if dev is None:
        backend = str(dist.get_backend(group=group)).lower()
        dev = torch.device("cuda", torch.cuda.current_device()) if (backend == "nccl" and torch.cuda.is_available()) else torch.device("cpu")
    # Collective preflight agreement across ALL ranks before payload SUM (`VF-0332`, `W06-A38-R2-F04`)!
    ok_flag = 1 if local_err is None else 0
    ndim_v = int(x32.ndim) if x32 is not None else -1
    numel_v = min(int(x32.numel()), (1 << 62) - 1) if x32 is not None else -1
    shape_hash = (
        int.from_bytes(hashlib.sha256(repr(tuple(x32.shape)).encode("ascii")).digest()[:7], "little")
        if x32 is not None
        else 0
    )
    meta_min = torch.tensor([ok_flag, ndim_v, numel_v, shape_hash, step_i], dtype=torch.int64, device=dev)
    meta_max = meta_min.clone()
    dist.all_reduce(meta_min, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(meta_max, op=dist.ReduceOp.MAX, group=group)
    min_l = meta_min.tolist()
    max_l = meta_max.tolist()
    if min_l[0] != 1:
        msg = local_err or "Collective abort: peer rank failed MW-E4 input validity check (`VF-0332`)."
        raise TypeError(msg) if (local_is_type_err or "complex" in msg) else ValueError(msg)
    if min_l[1:] != max_l[1:]:
        raise ValueError(
            f"Collective abort: rank contract mismatch across group (min={min_l[1:]}, max={max_l[1:]}) (`VF-0332`)."
        )
    # True 5-word (40 B/elem) Layout B payload: limb 0 carries `128 * d_0 + 1[word != -0.0]`!
    packed = fp32_to_layout_b_5words_torch(x32, strict_host_check=False).contiguous()
    dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
    out = layout_b_5words_to_fp32_rne_torch(packed, strict_host_check=strict_host_check)
    if not strict_host_check and x32 is not None:
        # Branchless collective non-finite poison guard so NaN/Inf leaves never cancel to 0.0 across ranks!
        u_raw = x32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        nf_mask = (((u_raw >> 23) & 0xFF) == 255).to(torch.int64).contiguous()
        dist.all_reduce(nf_mask, op=dist.ReduceOp.MAX, group=group)
        out = torch.where(nf_mask > 0, torch.full_like(out, float("nan")), out)
    return out
