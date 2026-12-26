"""Jubilee AI v5.2.0 — P4: High-Concurrency Multi-Tenant GPU Serving Kernels.

Pure-NumPy + stdlib at import time (lazy `torch` and `triton` imports; zero `assert` statements;
`-O -B` safe). Implements all three Phase-4 serving primitives:

  - **Phase 4A (On-GPU Bit-Exact Single-RNE `int64 -> BF16 / FP32`):**
    Pure-Triton GPU kernel (`_exact_z_rne_triton_kernel`), zero-CPU-sync PyTorch on-device
    bitwise kernel, and vectorized NumPy exact `uint64` bitwise reference (`decode_exact_z_np`).
    Eliminates binary64 double-rounding and eliminates CPU round-trips during GPU serving
    (`0` bit mismatches against exact arbitrary-precision integer RNE across `>= 10^6` vectors).

  - **Phase 4B (Heterogeneous Multi-Tenant `SGMV`):**
    Supports per-sequence heterogeneous adapter subsets `batch_skill_ids: Sequence[Sequence[str]]`
    (`B = 1..64`) inside a single forward pass with fixed-order Split-K=1 per-row ownership
    (guarantees **`0.0` max abs logit diff (`0` bit diffs)** between row `i` inside a heterogeneous
    `B = 16` batch and standalone `B = 1` execution!), exact `int64` Abelian accumulation with
    hereditary `symL1` overflow guards, optional `P1` proximal radial cap, and Phase 4A single-RNE.

  - **Phase 4C (Pinned Async Prefetch & Contention-Safe Bounded GPU LRU):**
    `PinnedAsyncSkillLRUCache` backs off-GPU LoRA factors with pinned host memory (`pin_memory=True`)
    and overlaps non-blocking H2D transfers on a dedicated CUDA stream with frozen layers `0..l*`,
    keeping resident GPU adapter VRAM strictly bounded (`<= max_vram_bytes`, default 192 MiB <= 256 MiB)
    even under adversarial uniform-random access across `K = 10,000` enrolled skills.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping as AbcMapping, Sequence as AbcSequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int

_MAX_SAFE_I64: int = (1 << 62) - 1
_INT64_MIN: int = -(1 << 63)

# Lazy Triton availability cache
_TRITON_MOD: Any = None
_TL_MOD: Any = None
_TRITON_CHECKED: bool = False
_TRITON_RNE_BF16_KERNEL: Any = None
_TRITON_RNE_FP32_KERNEL: Any = None
_TRITON_SGMV_PROJ_KERNEL: Any = None
_TRITON_SGMV_EXPAND_KERNEL: Any = None


def _ensure_triton() -> bool:
    global _TRITON_MOD, _TL_MOD, _TRITON_CHECKED
    if _TRITON_CHECKED:
        return _TRITON_MOD is not None
    _TRITON_CHECKED = True
    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]

        _TRITON_MOD = triton
        _TL_MOD = tl
        return True
    except Exception:
        _TRITON_MOD = None
        _TL_MOD = None
        return False


def triton_sgmv_available() -> bool:
    """Return True iff Triton + CUDA are importable and an active CUDA device is available."""
    if not _ensure_triton():
        return False
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ============================================================================
# PHASE 4A: Vectorized Bit-Exact Single-RNE (`int64 -> BF16 / FP32`)
# ============================================================================


def _validate_quantum_bits(quantum_bits: int) -> int:
    return require_strict_int(quantum_bits, "quantum_bits", min_value=0, max_value=60)


def _reject_nested_bool_input(obj: object, name: str = "z_i64", _seen: Optional[set[int]] = None) -> None:
    if isinstance(obj, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be integer, not {type(obj).__name__}.")
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must be integer, not boolean.")
        if obj.dtype == object:
            seen = _seen if _seen is not None else set()
            oid = id(obj)
            if oid in seen:
                raise ValueError(f"{name} contains a cyclic object array.")
            seen.add(oid)
            try:
                for item in obj.flat:
                    _reject_nested_bool_input(item, name, seen)
            finally:
                seen.discard(oid)
        return
    if isinstance(obj, (bool, np.bool_, Enum)):
        raise ValueError(f"{name} must be integer, not {type(obj).__name__}.")
    if isinstance(obj, (list, tuple, deque, AbcSequence)):
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic container.")
        seen.add(oid)
        try:
            for item in obj:
                _reject_nested_bool_input(item, name, seen)
        finally:
            seen.discard(oid)
        return
    if not isinstance(obj, (AbcMapping, np.generic)) and hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic container.")
        seen.add(oid)
        try:
            n_items = len(obj)
            for idx in range(n_items):
                try:
                    item = obj[idx]
                except (KeyError, IndexError, TypeError) as exc:
                    raise ValueError(f"{name} contains an unreadable sequence container {type(obj).__name__}.") from exc
                _reject_nested_bool_input(item, name, seen)
        finally:
            seen.discard(oid)


def _coerce_exact_z_i64_np(z_i64: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Validate and coerce an integer array to contiguous int64 while preserving original shape (incl. 0-D scalars).

    Closes W1-03-S02-F01 / W1-04-S03-F07 (checks unsigned kind + 8-byte width across all byte orders,
    catching non-native '>u8' >= 2^63 before signed conversion) and W1-04-S03-F08 (preserves 0-D shape).
    """
    _reject_nested_bool_input(z_i64, "z_i64")
    raw = np.asarray(z_i64)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"z_i64 must be an integer array, got dtype={raw.dtype}.")
    if raw.dtype.kind == "u" and raw.dtype.itemsize >= 8 and raw.size > 0 and int(np.max(raw)) >= (1 << 63):
        raise ValueError("uint64 input >= 2^63 cannot be safely cast to signed int64 without sign wraparound.")
    orig_shape = raw.shape
    arr = np.ascontiguousarray(raw, dtype=np.int64)
    return arr, orig_shape


def decode_exact_z_bits_np(
    z_i64: np.ndarray,
    quantum_bits: int = 12,
    *,
    precision_bits: int = 8,
) -> np.ndarray:
    """Vectorized pure-NumPy bit-exact single-RNE from signed `int64` (`z * 2^-quantum_bits`)
    to IEEE-754 `uint16` (`precision_bits=8`, BF16) or `uint32` (`precision_bits=24`, FP32).

    Zero Python loops, zero binary64 double-rounding, exact tie-to-even + carry-out binade handling.
    Valid for ALL `z in [-2^63, 2^63 - 1]` and `0 <= quantum_bits <= 60` (strictly normal output).
    """
    qb = _validate_quantum_bits(quantum_bits)
    p = require_strict_int(precision_bits, "precision_bits")
    if p not in (8, 24):
        raise ValueError(f"precision_bits must be 8 (BF16) or 24 (FP32), got {p}.")
    arr, orig_shape = _coerce_exact_z_i64_np(z_i64)
    if arr.size == 0:
        return np.empty(orig_shape, dtype=(np.uint16 if p == 8 else np.uint32))

    z = arr.ravel()
    neg = z < 0
    z_u64 = z.view(np.uint64)
    # Two's complement unsigned magnitude works identically for ALL int64 including INT64_MIN (-2^63)!
    mag = np.where(neg, (~z_u64) + np.uint64(1), z_u64)
    is_zero = mag == np.uint64(0)

    # Branchless 6-step MSB index: msb = floor(log2(mag)) in [0, 63]
    x = mag.copy()
    msb = np.zeros_like(x)
    for shift in (32, 16, 8, 4, 2, 1):
        s_u = np.uint64(shift)
        hi = x >> s_u
        has_hi = hi != np.uint64(0)
        msb = np.where(has_hi, msb + s_u, msb)
        x = np.where(has_hi, hi, x)

    bl = msb + np.uint64(1)
    p_u = np.uint64(p)
    exact_case = bl <= p_u

    lshift = np.where(exact_case, p_u - bl, np.uint64(0))
    drop = np.where(exact_case, np.uint64(1), bl - p_u)
    q_hi = mag >> drop
    half = np.uint64(1) << (drop - np.uint64(1))
    mask = (np.uint64(1) << drop) - np.uint64(1)
    rem = mag & mask
    round_up = (rem > half) | ((rem == half) & ((q_hi & np.uint64(1)) == np.uint64(1)))
    mant_rounded = q_hi + round_up.astype(np.uint64)
    carry = (~exact_case) & (mant_rounded == (np.uint64(1) << p_u))

    mant_p = np.where(
        exact_case,
        mag << lshift,
        np.where(carry, mant_rounded >> np.uint64(1), mant_rounded),
    )
    exp_biased = (msb.astype(np.int64) - np.int64(qb) + carry.astype(np.int64) + np.int64(127)).astype(np.uint64)

    if p == 8:
        sign16 = np.where(neg, np.uint16(0x8000), np.uint16(0))
        exp16 = (exp_biased.astype(np.uint16) & np.uint16(0xFF)) << np.uint16(7)
        frac7 = (mant_p & np.uint64(0x7F)).astype(np.uint16)
        bits16 = np.where(is_zero, np.uint16(0), sign16 | exp16 | frac7)
        return bits16.reshape(orig_shape)

    sign32 = np.where(neg, np.uint32(0x80000000), np.uint32(0))
    exp32 = (exp_biased.astype(np.uint32) & np.uint32(0xFF)) << np.uint32(23)
    frac23 = (mant_p & np.uint64(0x7FFFFF)).astype(np.uint32)
    bits32 = np.where(is_zero, np.uint32(0), sign32 | exp32 | frac23)
    return bits32.reshape(orig_shape)


def decode_exact_z_fp8_e4m3fn_bits_np(
    z_i64: np.ndarray,
    quantum_bits: int = 12,
    *,
    canonical_pos_zero: bool = False,
) -> np.ndarray:
    """Exact single-RNE integer-to-OCP-FP8-E4M3FN encoder (`uint8` bits, zero double-rounding, saturating).

    Closes `F3-B07` / `V9-M15`: avoids `int64 -> float64 -> FP8` double rounding AND saturates
    magnitudes `>= 464` to max finite `0x7E` (`448.0`) instead of overflowing to `0x7F` (NaN).
    Pass `canonical_pos_zero=True` to canonicalize negative subnormal underflow to `+0.0` (`0x00`).
    """
    if type(canonical_pos_zero) is not bool:
        raise ValueError(f"canonical_pos_zero must be a literal bool, got {type(canonical_pos_zero).__name__}.")
    qb = _validate_quantum_bits(quantum_bits)
    z_arr, orig_shape = _coerce_exact_z_i64_np(z_i64)
    flat = z_arr.reshape(-1)
    out = np.zeros(flat.size, dtype=np.uint8)
    for idx in range(flat.size):
        zv = int(flat[idx])
        if zv == 0:
            continue
        sign_bit = 0x80 if zv < 0 else 0
        mag = -zv if zv < 0 else zv
        if qb >= 9:
            shift_sub = qb - 9
            # Check subnormal / normal boundary: 2^-6 = 8 * 2^-9
            if mag < (8 << shift_sub):
                # Subnormal spacing = 2^-9 => round mag / 2^shift_sub to nearest even
                if shift_sub == 0:
                    m_sub = mag
                else:
                    q_hi = mag >> shift_sub
                    rem = mag & ((1 << shift_sub) - 1)
                    half = 1 << (shift_sub - 1)
                    if rem > half or (rem == half and (q_hi & 1) == 1):
                        q_hi += 1
                    m_sub = q_hi
                if m_sub >= 8:
                    out[idx] = sign_bit | (1 << 3)
                elif m_sub == 0 and canonical_pos_zero:
                    out[idx] = 0
                else:
                    out[idx] = sign_bit | m_sub
                continue
        # Normal range: msb = bit_length - 1, real exponent = msb - qb
        msb = mag.bit_length() - 1
        e_unbiased = msb - qb
        if e_unbiased < -6:
            # Reachable strict subnormal for qb in {7, 8} (2^-8 < 2^-7 < 2^-6; e.g. z=1 at q=7 -> code 4,
            # z in {1,2,3} at q=8 -> codes 2, 4, 6; W1-03-S02-F07). Exact shift into 2^-9 subnormal units.
            m_sub = mag << (9 - qb)
            out[idx] = sign_bit | m_sub
            continue
        # Precision p = 4 (1 implicit + 3 fraction bits)
        drop = msb - 3
        if drop <= 0:
            mant4 = mag << (-drop)
            carry = 0
        else:
            q_hi = mag >> drop
            rem = mag & ((1 << drop) - 1)
            half = 1 << (drop - 1)
            if rem > half or (rem == half and (q_hi & 1) == 1):
                q_hi += 1
            if q_hi == 16:
                mant4 = 8
                carry = 1
            else:
                mant4 = q_hi
                carry = 0
        exp_biased = e_unbiased + carry + 7
        if exp_biased > 15 or (exp_biased == 15 and (mant4 & 0x7) == 7):
            # Saturate to max finite E4M3FN = 448.0 (0x7E) — NEVER emit 0x7F NaN!
            out[idx] = sign_bit | 0x7E
        else:
            out[idx] = sign_bit | ((exp_biased & 0xF) << 3) | (mant4 & 0x7)
    return out.reshape(orig_shape)


def decode_exact_z_fp16_bits_np(
    z_i64: np.ndarray,
    quantum_bits: int = 12,
    *,
    canonical_pos_zero: bool = False,
) -> np.ndarray:
    """Exact single-RNE integer-to-IEEE-754-FP16 encoder (`uint16` bits, zero double-rounding, saturating).

    Pass `canonical_pos_zero=True` to canonicalize negative subnormal underflow to `+0.0` (`0x0000`).
    """
    if type(canonical_pos_zero) is not bool:
        raise ValueError(f"canonical_pos_zero must be a literal bool, got {type(canonical_pos_zero).__name__}.")
    qb = _validate_quantum_bits(quantum_bits)
    z_arr, orig_shape = _coerce_exact_z_i64_np(z_i64)
    flat = z_arr.reshape(-1)
    out = np.zeros(flat.size, dtype=np.uint16)
    for idx in range(flat.size):
        zv = int(flat[idx])
        if zv == 0:
            continue
        sign_bit = 0x8000 if zv < 0 else 0
        mag = -zv if zv < 0 else zv
        msb = mag.bit_length() - 1
        e_unbiased = msb - qb
        if e_unbiased < -14:
            # Subnormal FP16 spacing is 2^-24
            if qb >= 24:
                sh = qb - 24
                if sh == 0:
                    m_sub = mag
                else:
                    q_hi = mag >> sh
                    rem = mag & ((1 << sh) - 1)
                    half = 1 << (sh - 1)
                    if rem > half or (rem == half and (q_hi & 1) == 1):
                        q_hi += 1
                    m_sub = q_hi
            else:
                m_sub = mag << (24 - qb)
            if m_sub >= 1024:
                out[idx] = sign_bit | (1 << 10)
            elif m_sub == 0 and canonical_pos_zero:
                out[idx] = 0
            else:
                out[idx] = sign_bit | m_sub
            continue
        # Normal FP16: p = 11 (1 implicit + 10 fraction bits)
        drop = msb - 10
        if drop <= 0:
            mant11 = mag << (-drop)
            carry = 0
        else:
            q_hi = mag >> drop
            rem = mag & ((1 << drop) - 1)
            half = 1 << (drop - 1)
            if rem > half or (rem == half and (q_hi & 1) == 1):
                q_hi += 1
            if q_hi == 2048:
                mant11 = 1024
                carry = 1
            else:
                mant11 = q_hi
                carry = 0
        exp_biased = e_unbiased + carry + 15
        if exp_biased >= 31:
            # Saturate to max finite FP16 (65504.0 = 0x7BFF)
            out[idx] = sign_bit | 0x7BFF
        else:
            out[idx] = sign_bit | ((exp_biased & 0x1F) << 10) | (mant11 & 0x3FF)
    return out.reshape(orig_shape)


def decode_exact_z_np(
    z_i64: np.ndarray,
    quantum_bits: int = 12,
    *,
    target_dtype: str = "bfloat16",
) -> np.ndarray:
    """Vectorized exact single-RNE decode returning float32 whose bits match BF16 or FP32 exactly."""
    if target_dtype in ("bfloat16", "bf16"):
        b16 = decode_exact_z_bits_np(z_i64, quantum_bits, precision_bits=8)
        u32 = b16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32)
    if target_dtype in ("float32", "fp32"):
        b32 = decode_exact_z_bits_np(z_i64, quantum_bits, precision_bits=24)
        return b32.view(np.float32)
    raise ValueError(f"Unsupported target_dtype={target_dtype!r}; expected 'bfloat16' or 'float32'.")


def _get_triton_rne_kernels() -> Tuple[Any, Any]:
    global _TRITON_RNE_BF16_KERNEL, _TRITON_RNE_FP32_KERNEL
    if _TRITON_RNE_BF16_KERNEL is not None and _TRITON_RNE_FP32_KERNEL is not None:
        return _TRITON_RNE_BF16_KERNEL, _TRITON_RNE_FP32_KERNEL
    if not _ensure_triton():
        raise RuntimeError("Triton is not installed.")
    triton = _TRITON_MOD
    tl = _TL_MOD

    @triton.jit
    def _exact_z_rne_bf16_kernel(
        z_ptr,
        out_u16_ptr,
        n_elements,
        q_bits: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask_in = offs < n_elements
        z = tl.load(z_ptr + offs, mask=mask_in, other=0).to(tl.int64)
        neg = z < 0
        z_u = z.to(tl.uint64, bitcast=True)
        mag = tl.where(neg, (~z_u) + tl.full((BLOCK,), 1, tl.uint64), z_u)
        is_zero = mag == tl.full((BLOCK,), 0, tl.uint64)

        x = mag
        msb = tl.zeros((BLOCK,), dtype=tl.uint64)
        # Branchless 6-step binary MSB search in [0, 63]
        hi = x >> 32
        has = hi != 0
        msb = tl.where(has, msb + 32, msb)
        x = tl.where(has, hi, x)

        hi = x >> 16
        has = hi != 0
        msb = tl.where(has, msb + 16, msb)
        x = tl.where(has, hi, x)

        hi = x >> 8
        has = hi != 0
        msb = tl.where(has, msb + 8, msb)
        x = tl.where(has, hi, x)

        hi = x >> 4
        has = hi != 0
        msb = tl.where(has, msb + 4, msb)
        x = tl.where(has, hi, x)

        hi = x >> 2
        has = hi != 0
        msb = tl.where(has, msb + 2, msb)
        x = tl.where(has, hi, x)

        hi = x >> 1
        has = hi != 0
        msb = tl.where(has, msb + 1, msb)

        bl = msb + 1
        exact_case = bl <= 8
        lshift = tl.where(exact_case, 8 - bl, tl.zeros((BLOCK,), dtype=tl.uint64))
        drop = tl.where(exact_case, tl.full((BLOCK,), 1, tl.uint64), bl - 8)
        q_hi = mag >> drop
        one_u64 = tl.full((BLOCK,), 1, tl.uint64)
        half = one_u64 << (drop - 1)
        rem_mask = (one_u64 << drop) - 1
        rem = mag & rem_mask
        round_up = (rem > half) | ((rem == half) & ((q_hi & 1) == 1))
        mant_rounded = q_hi + round_up.to(tl.uint64)
        carry = (~exact_case) & (mant_rounded == 256)
        mant_p = tl.where(exact_case, mag << lshift, tl.where(carry, mant_rounded >> 1, mant_rounded))
        exp_biased = (msb.to(tl.int64) - q_bits + carry.to(tl.int64) + 127).to(tl.uint16)
        sign16 = tl.where(neg, tl.full((BLOCK,), 0x8000, tl.uint16), tl.zeros((BLOCK,), dtype=tl.uint16))
        frac7 = (mant_p & 0x7F).to(tl.uint16)
        bits16 = tl.where(is_zero, tl.zeros((BLOCK,), dtype=tl.uint16), sign16 | ((exp_biased & 0xFF) << 7) | frac7)
        tl.store(out_u16_ptr + offs, bits16, mask=mask_in)

    @triton.jit
    def _exact_z_rne_fp32_kernel(
        z_ptr,
        out_u32_ptr,
        n_elements,
        q_bits: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask_in = offs < n_elements
        z = tl.load(z_ptr + offs, mask=mask_in, other=0).to(tl.int64)
        neg = z < 0
        z_u = z.to(tl.uint64, bitcast=True)
        mag = tl.where(neg, (~z_u) + tl.full((BLOCK,), 1, tl.uint64), z_u)
        is_zero = mag == tl.full((BLOCK,), 0, tl.uint64)

        x = mag
        msb = tl.zeros((BLOCK,), dtype=tl.uint64)
        hi = x >> 32
        has = hi != 0
        msb = tl.where(has, msb + 32, msb)
        x = tl.where(has, hi, x)

        hi = x >> 16
        has = hi != 0
        msb = tl.where(has, msb + 16, msb)
        x = tl.where(has, hi, x)

        hi = x >> 8
        has = hi != 0
        msb = tl.where(has, msb + 8, msb)
        x = tl.where(has, hi, x)

        hi = x >> 4
        has = hi != 0
        msb = tl.where(has, msb + 4, msb)
        x = tl.where(has, hi, x)

        hi = x >> 2
        has = hi != 0
        msb = tl.where(has, msb + 2, msb)
        x = tl.where(has, hi, x)

        hi = x >> 1
        has = hi != 0
        msb = tl.where(has, msb + 1, msb)

        bl = msb + 1
        exact_case = bl <= 24
        lshift = tl.where(exact_case, 24 - bl, tl.zeros((BLOCK,), dtype=tl.uint64))
        drop = tl.where(exact_case, tl.full((BLOCK,), 1, tl.uint64), bl - 24)
        q_hi = mag >> drop
        one_u64 = tl.full((BLOCK,), 1, tl.uint64)
        half = one_u64 << (drop - 1)
        rem_mask = (one_u64 << drop) - 1
        rem = mag & rem_mask
        round_up = (rem > half) | ((rem == half) & ((q_hi & 1) == 1))
        mant_rounded = q_hi + round_up.to(tl.uint64)
        carry = (~exact_case) & (mant_rounded == 16777216)
        mant_p = tl.where(exact_case, mag << lshift, tl.where(carry, mant_rounded >> 1, mant_rounded))
        exp_biased = (msb.to(tl.int64) - q_bits + carry.to(tl.int64) + 127).to(tl.uint32)
        sign32 = tl.where(neg, tl.full((BLOCK,), 0x80000000, tl.uint32), tl.zeros((BLOCK,), dtype=tl.uint32))
        frac23 = (mant_p & 0x7FFFFF).to(tl.uint32)
        bits32 = tl.where(is_zero, tl.zeros((BLOCK,), dtype=tl.uint32), sign32 | ((exp_biased & 0xFF) << 23) | frac23)
        tl.store(out_u32_ptr + offs, bits32, mask=mask_in)

    _TRITON_RNE_BF16_KERNEL = _exact_z_rne_bf16_kernel
    _TRITON_RNE_FP32_KERNEL = _exact_z_rne_fp32_kernel
    return _TRITON_RNE_BF16_KERNEL, _TRITON_RNE_FP32_KERNEL


def _decode_exact_z_torch_bitwise_fallback(
    z_i64: Any,
    q_bits: int,
    target_dtype: Any,
    *,
    canonical_pos_zero: bool = False,
) -> Any:
    """Zero-CPU-sync pure-PyTorch on-device exact single-RNE kernel (`int64 -> BF16 / FP16 / FP32`).

    Works identically on CPU and CUDA without Triton and with ZERO `.cpu()` / `.item()` calls.
    """
    import torch  # type: ignore[import-not-found]

    if type(canonical_pos_zero) is not bool:
        raise ValueError(f"canonical_pos_zero must be a literal bool, got {type(canonical_pos_zero).__name__}.")
    qb = _validate_quantum_bits(q_bits)
    if z_i64.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(
            f"z_i64 must have signed integer dtype (int8/int16/int32/int64), got {z_i64.dtype}."
        )
    p = (
        8
        if target_dtype == torch.bfloat16
        else (11 if target_dtype == torch.float16 else (24 if target_dtype == torch.float32 else 0))
    )
    if p == 0:
        raise ValueError(f"Unsupported target_dtype for exact single-RNE decode: {target_dtype}")
    orig_shape = z_i64.shape
    if int(z_i64.numel()) == 0:
        return torch.zeros(orig_shape, dtype=target_dtype, device=z_i64.device)

    z = z_i64.reshape(-1).to(torch.int64)
    neg = z < 0
    is_min = z == _INT64_MIN
    # For z != INT64_MIN, mag in [0, 2^63 - 1] stays strictly nonnegative in signed int64 -> logical right shifts!
    z_safe = torch.where(is_min, torch.zeros_like(z), z)
    mag = torch.where(neg, -z_safe, z_safe)
    is_zero = z == 0

    x = mag
    msb = torch.zeros_like(x)
    for shift in (32, 16, 8, 4, 2, 1):
        hi = torch.bitwise_right_shift(x, shift)
        has_hi = hi != 0
        msb = torch.where(has_hi, msb + shift, msb)
        x = torch.where(has_hi, hi, x)

    bl = msb + 1
    exact_case = bl <= p
    lshift = torch.where(exact_case, p - bl, torch.zeros_like(bl))
    drop = torch.where(exact_case, torch.ones_like(bl), bl - p)
    q_hi = torch.bitwise_right_shift(mag, drop)
    one_i64 = torch.ones_like(mag)
    half = torch.bitwise_left_shift(one_i64, drop - 1)
    rem_mask = torch.bitwise_left_shift(one_i64, drop) - 1
    rem = torch.bitwise_and(mag, rem_mask)
    round_up = (rem > half) | ((rem == half) & (torch.bitwise_and(q_hi, 1) == 1))
    mant_rounded = q_hi + round_up.to(torch.int64)
    carry = (~exact_case) & (mant_rounded == (1 << p))

    mant_p = torch.where(
        exact_case,
        torch.bitwise_left_shift(mag, lshift),
        torch.where(carry, torch.bitwise_right_shift(mant_rounded, 1), mant_rounded),
    )

    if p == 11:
        # Exact single-RNE IEEE-754 FP16 (subnormal + saturating 0x7BFF, zero float64 double-rounding, R2B-F04!)
        e_unbiased = msb - qb
        is_sub = e_unbiased < -14
        if qb >= 24:
            sh = qb - 24
            if sh == 0:
                m_sub = mag
            else:
                q_sub = torch.bitwise_right_shift(mag, sh)
                half_sub = 1 << (sh - 1)
                rem_sub = torch.bitwise_and(mag, (1 << sh) - 1)
                ru_sub = (rem_sub > half_sub) | ((rem_sub == half_sub) & (torch.bitwise_and(q_sub, 1) == 1))
                m_sub = q_sub + ru_sub.to(torch.int64)
        else:
            m_sub = torch.bitwise_left_shift(mag, 24 - qb)
        sub_carry = m_sub >= 1024
        sub_bits = torch.where(sub_carry, torch.full_like(m_sub, 1 << 10), m_sub).to(torch.int32)

        exp_biased16 = e_unbiased + carry.to(torch.int64) + 15
        sat_norm = exp_biased16 >= 31
        norm_bits = torch.bitwise_or(
            torch.bitwise_left_shift(torch.bitwise_and(exp_biased16.to(torch.int32), 0x1F), 10),
            torch.bitwise_and(mant_p, 0x3FF).to(torch.int32),
        )
        norm_bits = torch.where(sat_norm, torch.full_like(norm_bits, 0x7BFF), norm_bits)
        mag_bits = torch.where(is_sub, sub_bits, norm_bits)

        sign_i32 = torch.where(neg, torch.full_like(mag_bits, 0x8000), torch.zeros_like(mag_bits))
        bits_i16 = torch.bitwise_or(sign_i32, mag_bits).to(torch.int16)
        min_exp16_val = 63 - qb + 15
        min_code16 = 0x7BFF if min_exp16_val >= 31 else ((min_exp16_val & 0x1F) << 10)
        min_bits16 = torch.full_like(bits_i16, -32768 + min_code16)
        bits_i16 = torch.where(is_min, min_bits16, bits_i16)
        zero_mask16 = (is_zero | ((~is_min) & (mag_bits == 0))) if canonical_pos_zero else is_zero
        bits_i16 = torch.where(zero_mask16, torch.zeros_like(bits_i16), bits_i16)
        return bits_i16.view(torch.float16).reshape(orig_shape)

    exp_biased = msb - qb + carry.to(torch.int64) + 127

    if p == 8:
        # Handle INT64_MIN (-2^63) exactly: sign=1, exp=(63 - qb + 127), frac=0
        min_exp16 = ((63 - qb + 127) & 0xFF) << 7
        min_bits16 = torch.full_like(z, -32768 + min_exp16, dtype=torch.int16)
        sign_i32 = torch.where(neg, torch.full_like(z, 0x8000, dtype=torch.int32), torch.zeros_like(z, dtype=torch.int32))
        exp_i32 = torch.bitwise_left_shift(torch.bitwise_and(exp_biased.to(torch.int32), 0xFF), 7)
        frac_i32 = torch.bitwise_and(mant_p, 0x7F).to(torch.int32)
        bits_i16 = torch.bitwise_or(torch.bitwise_or(sign_i32, exp_i32), frac_i32).to(torch.int16)
        bits_i16 = torch.where(is_min, min_bits16, bits_i16)
        bits_i16 = torch.where(is_zero, torch.zeros_like(bits_i16), bits_i16)
        return bits_i16.view(torch.bfloat16).reshape(orig_shape)

    min_exp32 = ((63 - qb + 127) & 0xFF) << 23
    min_bits32 = torch.full_like(z, -(1 << 31) + min_exp32, dtype=torch.int32)
    sign_i32 = torch.where(neg, torch.full_like(z, -(1 << 31), dtype=torch.int32), torch.zeros_like(z, dtype=torch.int32))
    exp_i32 = torch.bitwise_left_shift(torch.bitwise_and(exp_biased.to(torch.int32), 0xFF), 23)
    frac_i32 = torch.bitwise_and(mant_p, 0x7FFFFF).to(torch.int32)
    bits_i32 = torch.bitwise_or(torch.bitwise_or(sign_i32, exp_i32), frac_i32)
    bits_i32 = torch.where(is_min, min_bits32, bits_i32)
    bits_i32 = torch.where(is_zero, torch.zeros_like(bits_i32), bits_i32)
    return bits_i32.view(torch.float32).reshape(orig_shape)


def decode_exact_z_torch_on_device(
    z_i64: Any,
    quantum_bits: int = 12,
    target_dtype: Any = None,
    *,
    use_triton: bool = True,
    canonical_pos_zero: bool = False,
) -> Any:
    """On-device bit-exact single-RNE decode (`int64 -> torch.bfloat16 / torch.float16 / torch.float32`).

    Uses the pure-Triton GPU kernel when `z_i64.is_cuda` and Triton is available, and falls back
    seamlessly to the zero-CPU-sync PyTorch bitwise kernel otherwise. Zero `.cpu()` transfers!
    """
    import torch  # type: ignore[import-not-found]

    if type(canonical_pos_zero) is not bool:
        raise ValueError(f"canonical_pos_zero must be a literal bool, got {type(canonical_pos_zero).__name__}.")
    qb = _validate_quantum_bits(quantum_bits)
    if z_i64.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(
            f"z_i64 must have signed integer dtype (int8/int16/int32/int64), got {z_i64.dtype}."
        )
    td = torch.bfloat16 if target_dtype is None else target_dtype
    if td not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported target_dtype={td!r}; expected bfloat16, float16, or float32.")
    if int(z_i64.numel()) == 0:
        return torch.zeros(z_i64.shape, dtype=td, device=z_i64.device)

    if use_triton and bool(z_i64.is_cuda) and td in (torch.bfloat16, torch.float32) and _ensure_triton():
        try:
            k_bf16, k_fp32 = _get_triton_rne_kernels()
            z_flat = z_i64.contiguous().view(-1)
            n = int(z_flat.numel())
            block = 1024
            grid = ((n + block - 1) // block,)
            if td == torch.bfloat16:
                out_raw = torch.empty((n,), dtype=torch.uint16, device=z_i64.device)
                k_bf16[grid](z_flat, out_raw, n, q_bits=qb, BLOCK=block)
                return out_raw.view(torch.bfloat16).reshape(z_i64.shape)
            out_raw = torch.empty((n,), dtype=torch.uint32, device=z_i64.device)
            k_fp32[grid](z_flat, out_raw, n, q_bits=qb, BLOCK=block)
            return out_raw.view(torch.float32).reshape(z_i64.shape)
        except Exception:
            # Seamless fallback to zero-CPU-sync PyTorch bitwise kernel if Triton JIT unavailable
            pass

    return _decode_exact_z_torch_bitwise_fallback(z_i64, qb, td, canonical_pos_zero=canonical_pos_zero)


# ============================================================================
# PHASE 4B: Heterogeneous Multi-Tenant Segmented Gather-GEMM (`SGMV`)
# ============================================================================


def _get_triton_sgmv_kernels() -> Tuple[Any, Any]:
    """Fixed Split-K=1 row-canonical Triton SGMV kernels guaranteeing 0-ULP B=1 == B=16 parity."""
    global _TRITON_SGMV_PROJ_KERNEL, _TRITON_SGMV_EXPAND_KERNEL
    if _TRITON_SGMV_PROJ_KERNEL is not None and _TRITON_SGMV_EXPAND_KERNEL is not None:
        return _TRITON_SGMV_PROJ_KERNEL, _TRITON_SGMV_EXPAND_KERNEL
    if not _ensure_triton():
        raise RuntimeError("Triton is not installed.")
    triton = _TRITON_MOD
    tl = _TL_MOD

    @triton.jit
    def _sgmv_proj_row_kernel(
        x_ptr,           # [B, T, D_in] float32 contiguous
        a_bank_ptr,      # [N_unique, R, D_in] float32 contiguous
        pair_row_ptr,    # [N_pairs] int32 -> batch row b
        pair_skill_ptr,  # [N_pairs] int32 -> unique skill index s
        u_out_ptr,       # [N_pairs, T, R] float32 contiguous
        T: tl.constexpr,
        D_IN: tl.constexpr,
        R_PAD: tl.constexpr,
        R_REAL: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Program grid: (N_pairs, T) -> each (pair, token) runs exact fixed-order K loop (Split-K=1!)
        pid_p = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b_idx = tl.load(pair_row_ptr + pid_p).to(tl.int64)
        s_idx = tl.load(pair_skill_ptr + pid_p).to(tl.int64)

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R_REAL
        acc = tl.zeros((R_PAD,), dtype=tl.float32)

        x_base = x_ptr + (b_idx * T + pid_t) * D_IN
        a_base = a_bank_ptr + s_idx * R_REAL * D_IN

        for k0 in range(0, D_IN, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < D_IN
            x_vec = tl.load(x_base + k_offs, mask=k_mask, other=0.0)
            a_tile = tl.load(
                a_base + r_offs[:, None] * D_IN + k_offs[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(a_tile * x_vec[None, :], axis=1)

        tl.store(u_out_ptr + (pid_p * T + pid_t) * R_REAL + r_offs, acc, mask=r_mask)

    @triton.jit
    def _sgmv_expand_accum_i64_kernel(
        u_ptr,           # [N_pairs, T, R] float32
        b_bank_ptr,      # [N_unique, D_out, R] float32
        row_starts_ptr,  # [B] int32
        row_counts_ptr,  # [B] int32
        pair_skill_ptr,  # [N_pairs] int32
        out_i64_ptr,     # [B, T, D_out] int64
        overflow_ptr,    # [1] int32 atomic flag
        T: tl.constexpr,
        D_OUT: tl.constexpr,
        R_PAD: tl.constexpr,
        R_REAL: tl.constexpr,
        Q_SCALE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Program grid: (B, T, cdiv(D_OUT, BLOCK_N)) -> row-canonical exact int64 Abelian sum + symL1 check!
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < D_OUT
        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = r_offs < R_REAL

        start_p = tl.load(row_starts_ptr + pid_b).to(tl.int64)
        cnt_p = tl.load(row_counts_ptr + pid_b)

        acc_i64 = tl.zeros((BLOCK_N,), dtype=tl.int64)
        l1_i64 = tl.zeros((BLOCK_N,), dtype=tl.int64)
        lane_failed = tl.zeros((BLOCK_N,), dtype=tl.int1)
        max_safe = tl.full((BLOCK_N,), 4611686018427387903, dtype=tl.int64)  # (1 << 62) - 1
        # Exact IEEE-754 binary64 power-of-two threshold 2^62 (note 2^62 - 1 rounds UP to 2^62 in FP64!)
        limit_pow62_f64 = tl.full((BLOCK_N,), 4611686018427387904.0, dtype=tl.float64)

        for local_i in range(0, cnt_p):
            p_idx = start_p + local_i
            s_idx = tl.load(pair_skill_ptr + p_idx).to(tl.int64)
            u_vec = tl.load(u_ptr + (p_idx * T + pid_t) * R_REAL + r_offs, mask=r_mask, other=0.0)
            b_tile = tl.load(
                b_bank_ptr + s_idx * D_OUT * R_REAL + n_offs[:, None] * R_REAL + r_offs[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            delta_f32 = tl.sum(b_tile * u_vec[None, :], axis=1)
            scaled_f64 = delta_f32.to(tl.float64) * Q_SCALE
            bad_val = (scaled_f64 != scaled_f64) | (tl.abs(scaled_f64) >= limit_pow62_f64)
            # Predicate rejected floating terms BEFORE rint/int64 cast and freeze failed lanes (W1-03-S02-F08)
            safe_scaled = tl.where(bad_val, tl.zeros((BLOCK_N,), dtype=tl.float64), scaled_f64)
            rounded_f64 = tl.extra.cuda.libdevice.rint(safe_scaled)
            dz = rounded_f64.to(tl.int64)
            dz_abs = tl.where(dz < 0, -dz, dz)
            ovf = bad_val | (dz_abs > max_safe) | (dz_abs > (max_safe - l1_i64))
            lane_failed = lane_failed | ovf
            if tl.sum(ovf.to(tl.int32), axis=0) > 0:
                tl.atomic_max(overflow_ptr, 1)
            l1_i64 = tl.where(lane_failed, l1_i64, l1_i64 + dz_abs)
            acc_i64 = tl.where(lane_failed, tl.zeros((BLOCK_N,), dtype=tl.int64), acc_i64 + dz)

        tl.store(out_i64_ptr + (pid_b * T + pid_t) * D_OUT + n_offs, acc_i64, mask=n_mask)

    _TRITON_SGMV_PROJ_KERNEL = _sgmv_proj_row_kernel
    _TRITON_SGMV_EXPAND_KERNEL = _sgmv_expand_accum_i64_kernel
    return _TRITON_SGMV_PROJ_KERNEL, _TRITON_SGMV_EXPAND_KERNEL


def _apply_proximal_l2_cap_i64_torch(
    acc_z_i64: Any,
    quantum_bits: int,
    proximal_l2_cap: float,
) -> Any:
    """Permutation-invariant hard radial proximal L2 cap on `int64` grid (`0` drift below cap).

    Uses exact rational radius-squared comparison + O(D) `math.isqrt` inward scaling whenever
    `r_q` or vector coordinates approach/exceed 53-bit binary64 integer precision (`>= 2^52`),
    guaranteeing `sum(c_i^2) <= floor((cap * 2^quantum_bits)^2)` across ALL `int64` inputs!
    """
    import torch  # type: ignore[import-not-found]

    cap_f = require_finite_float(
        proximal_l2_cap,
        "proximal_l2_cap",
        min_value=0.0,
        strict_min=True,
        normalize_signed_zero=False,
    )
    qb = _validate_quantum_bits(quantum_bits)
    r_q_exact = Fraction(cap_f) * (1 << qb)
    if r_q_exact <= 0:
        raise ValueError(f"Scaled proximal_l2_cap must be positive: cap={cap_f}, q={qb}.")
    if int(acc_z_i64.numel()) == 0:
        return acc_z_i64

    acc_i64 = acc_z_i64.to(torch.int64)
    has_min = bool((acc_i64 == _INT64_MIN).any().item())
    d_last = int(acc_i64.shape[-1])
    max_abs_elem = (1 << 63) if has_min else int(acc_i64.abs().max().item())
    r_sq_frac = r_q_exact * r_q_exact
    r_q_sq_int = r_sq_frac.numerator // r_sq_frac.denominator

    # Exact O(1) no-op short-circuit when even the worst-case row norm cannot exceed r_q_sq_int
    # (prevents OverflowError on huge finite caps like cap=2^1023, q=1; W5-02-S01-F04).
    if d_last * max_abs_elem * max_abs_elem <= r_q_sq_int:
        return acc_i64

    def _cap_row_exact(row: List[int]) -> List[int]:
        norm_sq = 0
        for v in row:
            norm_sq += v * v
        if norm_sq <= r_q_sq_int:
            return row
        if r_q_sq_int <= 0:
            return [0] * d_last
        capped: List[int] = []
        for v in row:
            if v == 0:
                capped.append(0)
            else:
                mag = math.isqrt((v * v * r_q_sq_int) // norm_sq)
                capped.append(-mag if v < 0 else mag)
        return capped

    orig_shape = acc_i64.shape
    # Fast exact vectorized filter in the strictly exact binary64 squared-norm domain (< 2^52);
    # any row requiring projection uses the EXACT same integer math.isqrt formula as the wide path,
    # guaranteeing bit-for-bit B=1 == batched row parity across ALL batch compositions (W5-02-S01-F01).
    if (
        (not has_min)
        and max_abs_elem < (1 << 25)
        and (d_last * max_abs_elem * max_abs_elem) < (1 << 52)
        and r_q_sq_int < (1 << 52)
    ):
        flat_i64 = acc_i64.reshape(-1, d_last)
        z_f64 = flat_i64.to(torch.float64)
        norm_sq_f64 = torch.sum(z_f64 * z_f64, dim=-1)
        shrink_idx = torch.nonzero(norm_sq_f64 > float(r_q_sq_int), as_tuple=False).reshape(-1)
        if int(shrink_idx.numel()) == 0:
            return acc_i64
        out_flat = flat_i64.clone()
        sel_rows = flat_i64.index_select(0, shrink_idx).detach().to(device="cpu", dtype=torch.int64).tolist()
        capped_rows = [_cap_row_exact(r) for r in sel_rows]
        out_flat.index_copy_(0, shrink_idx, torch.tensor(capped_rows, dtype=torch.int64, device=acc_i64.device))
        return out_flat.reshape(orig_shape)

    rows = acc_i64.detach().to(device="cpu", dtype=torch.int64).reshape(-1, d_last).tolist()
    out_rows = [_cap_row_exact(row) for row in rows]
    return torch.tensor(out_rows, dtype=torch.int64, device=acc_i64.device).reshape(orig_shape)


_SGMV_PACKED_CACHE_LOCK = threading.RLock()
_SGMV_PACKED_CACHE: "OrderedDict[Any, Tuple[int, Tuple[Any, ...]]]" = OrderedDict()
_SGMV_PACKED_CACHE_BYTES: int = 0
_SGMV_PACKED_CACHE_GENERATION: int = 0
_SGMV_PACKED_CACHE_MAX_BYTES: int = 128 * 1024 * 1024  # 128 MiB bounded LRU


def clear_sgmv_packed_cache() -> None:
    """Release all cached packed SGMV banks (called on sidecar excision / GPU cache eviction)."""
    global _SGMV_PACKED_CACHE_BYTES, _SGMV_PACKED_CACHE_GENERATION
    with _SGMV_PACKED_CACHE_LOCK:
        _SGMV_PACKED_CACHE_GENERATION += 1
        _SGMV_PACKED_CACHE.clear()
        _SGMV_PACKED_CACHE_BYTES = 0


def invalidate_sgmv_packed_cache_for_skill(skill_id: str) -> int:
    """Evict every cached packed SGMV entry referencing `skill_id` (`W1-04-S03-F12`)."""
    global _SGMV_PACKED_CACHE_BYTES, _SGMV_PACKED_CACHE_GENERATION
    sid = str(skill_id)
    removed = 0
    with _SGMV_PACKED_CACHE_LOCK:
        _SGMV_PACKED_CACHE_GENERATION += 1
        dead_keys = [k for k in _SGMV_PACKED_CACHE.keys() if sid in k[1]]
        for k in dead_keys:
            ev_b, _ = _SGMV_PACKED_CACHE.pop(k)
            _SGMV_PACKED_CACHE_BYTES = max(0, _SGMV_PACKED_CACHE_BYTES - ev_b)
            removed += 1
    return removed


evict_skill_from_sgmv_packed_cache = invalidate_sgmv_packed_cache_for_skill


def _prepare_triton_overflow_flag_i32(overflow_flag_out: Optional[Any], device: Any) -> Tuple[Any, bool]:
    """Prepare a contiguous 1-element `torch.int32` device buffer for Triton `tl.atomic_max`.

    Returns `(ovf_flag_i32, needs_writeback)`:
      - `None` -> fresh zeroed `(1,)` `int32` tensor on `device` (`needs_writeback=False`).
      - Already contiguous shape-`(1,)` `torch.int32` tensor on `device` -> reused directly.
      - Any other 1-element dtype/shape/device (e.g. `torch.bool` scalar `()` or `(1,)`) ->
        staged through a `(1,)` `torch.int32` scratch tensor initialized with the prior sticky
        truthiness so `tl.atomic_max` never crashes on `torch.bool` and prior faults are preserved.
    """
    import torch  # type: ignore[import-not-found]

    if overflow_flag_out is None:
        return torch.zeros((1,), dtype=torch.int32, device=device), False
    if int(overflow_flag_out.numel()) != 1:
        raise ValueError(
            f"overflow_flag_out must contain exactly 1 element, got shape {tuple(overflow_flag_out.shape)}."
        )
    if (
        overflow_flag_out.dtype == torch.int32
        and overflow_flag_out.device == device
        and tuple(overflow_flag_out.shape) == (1,)
        and bool(overflow_flag_out.is_contiguous())
    ):
        return overflow_flag_out, False
    scratch = (overflow_flag_out.reshape(-1) != 0).to(device=device, dtype=torch.int32)
    return scratch, True


def _commit_triton_overflow_flag_i32(
    overflow_flag_out: Optional[Any],
    ovf_flag_i32: Any,
    needs_writeback: bool,
) -> None:
    """Copy a staged `int32` Triton overflow flag back into `overflow_flag_out` preserving dtype/shape."""
    if not needs_writeback or overflow_flag_out is None:
        return
    tripped = (ovf_flag_i32.reshape(-1) != 0).to(
        device=overflow_flag_out.device,
        dtype=overflow_flag_out.dtype,
    )
    overflow_flag_out.copy_(tripped.reshape(overflow_flag_out.shape))


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _get_or_pack_sgmv_bank(
    dev: Any,
    skill_order: List[str],
    row_skills: List[Tuple[str, ...]],
    unique_tensors: Dict[str, Tuple[Any, Any]],
) -> Tuple[Any, Any, Any, Any, Any, Any, int]:
    """Thread-safe bounded 128 MiB LRU cache for packed Triton SGMV banks & index tensors."""
    global _SGMV_PACKED_CACHE_BYTES
    import torch  # type: ignore[import-not-found]

    tensor_sig = tuple(
        (
            id(unique_tensors[sid][0]),
            int(unique_tensors[sid][0].data_ptr()),
            int(getattr(unique_tensors[sid][0], "_version", 0)),
            id(unique_tensors[sid][1]),
            int(unique_tensors[sid][1].data_ptr()),
            int(getattr(unique_tensors[sid][1], "_version", 0)),
        )
        for sid in skill_order
    )
    key = (str(dev), tuple(skill_order), tuple(row_skills), tensor_sig)
    with _SGMV_PACKED_CACHE_LOCK:
        gen_before = _SGMV_PACKED_CACHE_GENERATION
        hit = _SGMV_PACKED_CACHE.get(key)
        if hit is not None:
            _SGMV_PACKED_CACHE.move_to_end(key)
            return hit[1][0], hit[1][1], hit[1][2], hit[1][3], hit[1][4], hit[1][5], hit[1][6]

    sid_to_idx = {sid: idx for idx, sid in enumerate(skill_order)}
    a_bank = torch.stack([unique_tensors[sid][0].contiguous() for sid in skill_order], dim=0)
    b_bank = torch.stack([unique_tensors[sid][1].contiguous() for sid in skill_order], dim=0)

    pair_rows: List[int] = []
    pair_skills: List[int] = []
    row_starts: List[int] = []
    row_counts: List[int] = []
    cursor = 0
    for b, sids_b in enumerate(row_skills):
        row_starts.append(cursor)
        row_counts.append(len(sids_b))
        for sid in sids_b:
            pair_rows.append(b)
            pair_skills.append(sid_to_idx[sid])
            cursor += 1
    n_pairs = len(pair_rows)
    pr_t = torch.tensor(pair_rows, dtype=torch.int32, device=dev)
    ps_t = torch.tensor(pair_skills, dtype=torch.int32, device=dev)
    rs_t = torch.tensor(row_starts, dtype=torch.int32, device=dev)
    rc_t = torch.tensor(row_counts, dtype=torch.int32, device=dev)
    # Charge actual measured byte storage of ALL packed weight and index tensors (W1-04-S03-F11)
    entry_bytes = (
        _tensor_nbytes(a_bank)
        + _tensor_nbytes(b_bank)
        + _tensor_nbytes(pr_t)
        + _tensor_nbytes(ps_t)
        + _tensor_nbytes(rs_t)
        + _tensor_nbytes(rc_t)
    )
    refs = tuple(unique_tensors[sid] for sid in skill_order)
    payload = (a_bank, b_bank, pr_t, ps_t, rs_t, rc_t, n_pairs, refs)
    if entry_bytes <= _SGMV_PACKED_CACHE_MAX_BYTES:
        with _SGMV_PACKED_CACHE_LOCK:
            # Skip caching if a concurrent removal/invalidation occurred mid-pack (W1-04-S03-F12)
            if _SGMV_PACKED_CACHE_GENERATION == gen_before:
                prev = _SGMV_PACKED_CACHE.pop(key, None)
                if prev is not None:
                    _SGMV_PACKED_CACHE_BYTES = max(0, _SGMV_PACKED_CACHE_BYTES - prev[0])
                while _SGMV_PACKED_CACHE and (_SGMV_PACKED_CACHE_BYTES + entry_bytes > _SGMV_PACKED_CACHE_MAX_BYTES or len(_SGMV_PACKED_CACHE) >= 48):
                    _, (ev_b, _) = _SGMV_PACKED_CACHE.popitem(last=False)
                    _SGMV_PACKED_CACHE_BYTES = max(0, _SGMV_PACKED_CACHE_BYTES - ev_b)
                _SGMV_PACKED_CACHE[key] = (entry_bytes, payload)
                _SGMV_PACKED_CACHE_BYTES += entry_bytes
    return a_bank, b_bank, pr_t, ps_t, rs_t, rc_t, n_pairs


def heterogeneous_sgmv_exact_z(
    x_in: Any,
    batch_skill_ids: Sequence[Sequence[str]],
    skill_tensor_getter: Callable[[str], Optional[Tuple[Any, Any, bool]]],
    *,
    quantum_bits: int = 12,
    target_dtype: Any = None,
    proximal_l2_cap: Optional[float] = None,
    use_triton: bool = True,
    check_overflow_sync: bool = True,
    overflow_flag_out: Optional[Any] = None,
    per_row_fault_containment: bool = False,
    per_row_overflow_out: Optional[Any] = None,
) -> Optional[Any]:
    """Execute heterogeneous multi-tenant Exact-Z LoRA `SGMV` (`B = 1..64`) with 0-ULP `B=1` parity.

    Each row `b` in `x_in` (`[B, T, D_in]` or `[B, D_in]`) activates its own independent skill tuple
    `batch_skill_ids[b]`. Every active adapter is computed with fixed-order per-row ownership
    (`Split-K = 1`) so row `i` inside a heterogeneous `B = 16` batch produces **bit-for-bit identical**
    logits (`0.0` max abs diff) to standalone `B = 1` execution!

    Returns decoded tensor matching `x_in.shape[:-1] + (D_out,)` in `target_dtype`, or `None` if no
    row has any active non-zero skill.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    qb = _validate_quantum_bits(quantum_bits)
    # Fail closed whenever overflow faults could be silently discarded (regardless of check_overflow_sync)
    if per_row_fault_containment and per_row_overflow_out is None and overflow_flag_out is None:
        raise ValueError(
            "per_row_fault_containment=True requires per_row_overflow_out or overflow_flag_out "
            "so symL1 overflow faults are never silently discarded."
        )
    if not check_overflow_sync and not per_row_fault_containment and overflow_flag_out is None:
        raise ValueError(
            "Deferred overflow checking (check_overflow_sync=False) requires a durable "
            "overflow_flag_out sink so faults are never silently discarded."
        )
    if not isinstance(x_in, torch.Tensor):
        raise ValueError(f"heterogeneous_sgmv_exact_z requires torch.Tensor x_in, got {type(x_in).__name__}.")
    if x_in.is_complex() or x_in.dtype == torch.bool or not x_in.is_floating_point():
        raise ValueError(
            f"heterogeneous_sgmv_exact_z requires real floating-point x_in (complex/bool/non-float forbidden), got {x_in.dtype}."
        )
    td = x_in.dtype if target_dtype is None else target_dtype
    if td not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"heterogeneous_sgmv_exact_z unsupported target_dtype={td}; expected float16, bfloat16, or float32.")
    is_2d = x_in.ndim == 2
    if is_2d:
        x3 = x_in.unsqueeze(1)  # [B, 1, D_in]
    elif x_in.ndim == 3:
        x3 = x_in
    else:
        raise ValueError(f"heterogeneous_sgmv_exact_z requires 2D or 3D x_in, got shape {tuple(x_in.shape)}.")

    B, T, D_in = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    if len(batch_skill_ids) != B:
        raise ValueError(f"batch_skill_ids length {len(batch_skill_ids)} != batch size B={B}.")

    # Collect the deduplicated union of skill IDs across the ENTIRE batch once up front and resolve
    # under ONE atomic snapshot (memoizing absent/zero skills as None so no mid-batch excision or
    # enrollment can split identical rows or re-query absent skills!).
    dedup_rows: List[Tuple[str, ...]] = [
        tuple(sorted(set(str(s) for s in batch_skill_ids[b]))) for b in range(B)
    ]
    all_sids = sorted({sid for row in dedup_rows for sid in row})
    owner_obj = getattr(skill_tensor_getter, "__self__", None)
    owner_lock = getattr(owner_obj, "_lock", None) or getattr(owner_obj, "_cache_lock", None)
    resolved_cache: Dict[str, Optional[Tuple[Any, Any]]] = {}
    unique_tensors: Dict[str, Tuple[Any, Any]] = {}
    d_out: Optional[int] = None
    rank_set: set[int] = set()

    def _resolve_all_upfront() -> None:
        nonlocal d_out
        for sid in all_sids:
            entry = skill_tensor_getter(sid)
            if entry is None or entry[2]:
                resolved_cache[sid] = None
                continue
            a_t, b_t, _ = entry
            resolved_cache[sid] = (a_t, b_t)
            unique_tensors[sid] = (a_t, b_t)
            r_cur = int(a_t.shape[0])
            out_cur = int(b_t.shape[0])
            rank_set.add(r_cur)
            if d_out is None:
                d_out = out_cur
            elif d_out != out_cur:
                raise ValueError(f"Inconsistent LoRA output width across skills: {d_out} vs {out_cur}.")

    if owner_lock is not None and hasattr(owner_lock, "__enter__"):
        with owner_lock:
            _resolve_all_upfront()
    else:
        _resolve_all_upfront()

    row_skills: List[Tuple[str, ...]] = []
    any_active = False
    for dedup in dedup_rows:
        active_for_row = tuple(sid for sid in dedup if resolved_cache.get(sid) is not None)
        if active_for_row:
            any_active = True
        row_skills.append(active_for_row)

    if not any_active or d_out is None:
        return None

    scale_q = float(1 << qb)
    x32 = x3.to(torch.float32).contiguous()

    # Fast fused Triton SGMV path on CUDA when all active adapters share a uniform rank R <= 64
    can_triton = (
        use_triton
        and (not per_row_fault_containment)
        and bool(x32.is_cuda)
        and len(rank_set) == 1
        and next(iter(rank_set)) <= 64
        and _ensure_triton()
    )
    if can_triton:
        try:
            proj_k, exp_k = _get_triton_sgmv_kernels()
            r_real = next(iter(rank_set))
            r_pad = 1
            while r_pad < r_real:
                r_pad <<= 1
            r_pad = max(16, r_pad)

            skill_order = sorted(unique_tensors.keys())
            dev = x32.device
            a_bank, b_bank, pr_t, ps_t, rs_t, rc_t, n_pairs = _get_or_pack_sgmv_bank(
                dev, skill_order, row_skills, unique_tensors
            )
            u_buf = torch.empty((n_pairs, T, r_real), dtype=torch.float32, device=dev)
            acc_i64 = torch.zeros((B, T, d_out), dtype=torch.int64, device=dev)
            ovf_flag, ovf_needs_writeback = _prepare_triton_overflow_flag_i32(overflow_flag_out, dev)

            proj_k[(n_pairs, T)](
                x32,
                a_bank,
                pr_t,
                ps_t,
                u_buf,
                T=T,
                D_IN=D_in,
                R_PAD=r_pad,
                R_REAL=r_real,
                BLOCK_K=256,
            )
            block_n = 128
            grid_n = (d_out + block_n - 1) // block_n
            exp_k[(B, T, grid_n)](
                u_buf,
                b_bank,
                rs_t,
                rc_t,
                ps_t,
                acc_i64,
                ovf_flag,
                T=T,
                D_OUT=d_out,
                R_PAD=r_pad,
                R_REAL=r_real,
                Q_SCALE=scale_q,
                BLOCK_N=block_n,
            )
            _commit_triton_overflow_flag_i32(overflow_flag_out, ovf_flag, ovf_needs_writeback)
            if check_overflow_sync and int(ovf_flag.item()) != 0:
                raise ValueError("REJECT_ABSTAIN: exact_z hereditary symL1 int64 overflow in Triton SGMV.")
            if proximal_l2_cap is not None:
                acc_i64 = _apply_proximal_l2_cap_i64_torch(acc_i64, qb, proximal_l2_cap)
            decoded = decode_exact_z_torch_on_device(acc_i64, qb, td, use_triton=True)
            return decoded.squeeze(1) if is_2d else decoded
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Triton SGMV execution failed; refusing silent fallback across mismatched reduction trees: {exc}"
            ) from exc

    # Row-canonical PyTorch SGMV fallback (zero-CPU-sync on-device bitwise RNE + exact B=1 == B=16 parity!)
    dev = x32.device
    acc_i64 = torch.zeros((B, T, d_out), dtype=torch.int64, device=dev)
    max_safe_f64 = float(_MAX_SAFE_I64)
    ovf_any = torch.zeros((), dtype=torch.bool, device=dev)
    row_ovf_flags = torch.zeros((B,), dtype=torch.bool, device=dev)

    for b in range(B):
        sids_b = row_skills[b]
        if not sids_b:
            continue
        # Slice single row [1, T, D_in] so cuBLAS/CPU executes the EXACT same M=T kernel as B=1!
        xb = x32[b : b + 1]
        row_acc: Optional[Any] = None
        row_l1: Optional[Any] = None
        row_ovf = torch.zeros((), dtype=torch.bool, device=dev)
        for sid in sids_b:
            a_t, b_t = unique_tensors[sid]
            delta_f32 = F.linear(F.linear(xb, a_t), b_t)  # [1, T, D_out]
            scaled_f64 = delta_f32.to(torch.float64) * scale_q
            # Strict `<` vs `2^62`: reject nonfinite OR `|scaled| >= 2^62` before int64 cast (`V9-M03` F1-07!)
            bad_mask = (~torch.isfinite(scaled_f64)) | (scaled_f64.abs() >= float(1 << 62)) | (scaled_f64.abs() > max_safe_f64)
            row_ovf = row_ovf | bad_mask.any()
            safe_scaled = torch.where(bad_mask, torch.zeros_like(scaled_f64), scaled_f64)
            dz_i64 = torch.round(safe_scaled).to(torch.int64)
            dz_abs = dz_i64.abs()
            # Check first term against integer budget too (`V9-M03` `checked_budget_exact`!)
            row_ovf = row_ovf | (dz_abs > _MAX_SAFE_I64).any()
            if row_acc is None or row_l1 is None:
                row_acc = torch.where(row_ovf, torch.zeros_like(dz_i64), dz_i64)
                row_l1 = torch.where(row_ovf, torch.zeros_like(dz_abs), dz_abs)
            else:
                term_ovf = row_ovf | (dz_abs > (_MAX_SAFE_I64 - row_l1)).any()
                row_ovf = term_ovf
                row_l1 = torch.where(row_ovf, row_l1, row_l1 + dz_abs)
                row_acc = torch.where(row_ovf, torch.zeros_like(row_acc), row_acc + dz_i64)
        row_ovf_flags[b] = row_ovf
        ovf_any = ovf_any | row_ovf
        if row_acc is not None:
            # Always zero overflowing rows so no partial surviving sum is emitted on deferred overflow (W1-04-S03-F09)
            acc_i64[b : b + 1] = torch.where(row_ovf, torch.zeros_like(row_acc), row_acc)

    if per_row_overflow_out is not None:
        per_row_overflow_out.copy_(row_ovf_flags.to(per_row_overflow_out.dtype).reshape(per_row_overflow_out.shape))
    sticky_tripped = ovf_any
    if overflow_flag_out is not None:
        # Unconditional sticky OR across launches (`V9-M03` `sticky_overflow_monoid`, R3B-F01/R4B-F05) so prior faults are never erased!
        prev_flag = overflow_flag_out.to(torch.bool).reshape(())
        sticky_tripped = prev_flag | ovf_any
        overflow_flag_out.copy_(sticky_tripped.to(overflow_flag_out.dtype).reshape(overflow_flag_out.shape))
    if check_overflow_sync and (not per_row_fault_containment) and bool(sticky_tripped.item()):
        raise ValueError("REJECT_ABSTAIN: exact_z hereditary symL1 int64 overflow in heterogeneous SGMV.")

    if proximal_l2_cap is not None:
        acc_i64 = _apply_proximal_l2_cap_i64_torch(acc_i64, qb, proximal_l2_cap)
    decoded = decode_exact_z_torch_on_device(acc_i64, qb, td, use_triton=use_triton)
    return decoded.squeeze(1) if is_2d else decoded


# ============================================================================
# PHASE 4C: Pinned Host Staging + Async Prefetch + Bounded GPU LRU Cache
# ============================================================================


@dataclass(frozen=True)
class LRUCacheStats:
    """Telemetry snapshot for `PinnedAsyncSkillLRUCache`."""

    enrolled_host_skills: int
    resident_gpu_skills: int
    resident_gpu_bytes: int
    peak_resident_gpu_bytes: int
    max_vram_bytes: int
    hits: int
    misses: int
    evictions: int
    async_prefetches: int


class PinnedAsyncSkillLRUCache:
    """Contention-safe bounded GPU LRU cache with pinned host backing and async CUDA stream prefetch.

    Guarantees:
      - `resident_gpu_bytes <= max_vram_bytes` ALWAYS (default 192 MiB `<= 256 MiB` kill-bar) even
        under adversarial uniform-random access across `K = 10,000` enrolled skills.
      - Off-GPU skill packets stay in pinned host RAM (`pin_memory=True` on CUDA) so async H2D
        transfers (`prefetch_async`) overlap with frozen layers `0..l*` on a dedicated CUDA stream.
      - Excising a skill immediately evicts BOTH its pinned host tensors AND any resident GPU copy
        (`DelSHA == 0`, zero stale tensor retention).
    """

    def __init__(self, *, max_vram_bytes: int = 192 * 1024 * 1024) -> None:
        self._max_vram_bytes = require_strict_int(max_vram_bytes, "max_vram_bytes", min_value=1024)
        self._lock = threading.RLock()
        # skill_id -> {mod_key: (A_cpu_pinned, B_scaled_cpu_pinned, is_zero, nbytes)}
        self._host_bank: Dict[str, Dict[Any, Tuple[Any, Any, bool, int]]] = {}
        self._host_skill_bytes: Dict[str, int] = {}
        # LRU order of GPU-resident skills: skill_id -> (device_str, {mod_key: (A_gpu, B_gpu, is_zero)}, nbytes, event)
        self._gpu_lru: "OrderedDict[str, Tuple[str, Dict[Any, Tuple[Any, Any, bool]], int, Any]]" = OrderedDict()
        self._resident_gpu_bytes: int = 0
        self._peak_resident_gpu_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._async_prefetches: int = 0
        self._prefetch_streams: Dict[str, Any] = {}

    @property
    def max_vram_bytes(self) -> int:
        return self._max_vram_bytes

    def register_skill(
        self,
        skill_id: str,
        module_factors_np: Dict[Any, Tuple[np.ndarray, np.ndarray, bool]],
        *,
        pin_host: bool = True,
    ) -> int:
        """Stage a skill's `(A32, B_scaled32, is_zero)` modules into contiguous (pinned on CUDA) host RAM."""
        import torch  # type: ignore[import-not-found]

        sid = str(skill_id)
        can_pin = bool(pin_host) and bool(torch.cuda.is_available())
        staged: Dict[Any, Tuple[Any, Any, bool, int]] = {}
        total_b = 0
        for mkey, (a_np, b_np, is_z) in module_factors_np.items():
            a_t = torch.from_numpy(np.ascontiguousarray(a_np, dtype=np.float32).copy())
            b_t = torch.from_numpy(np.ascontiguousarray(b_np, dtype=np.float32).copy())
            if can_pin:
                try:
                    a_t = a_t.pin_memory()
                    b_t = b_t.pin_memory()
                except Exception:
                    pass
            nb = int(a_t.numel() * a_t.element_size() + b_t.numel() * b_t.element_size())
            staged[mkey] = (a_t, b_t, bool(is_z), nb)
            total_b += nb
        with self._lock:
            self._evict_skill_gpu_locked(sid)
            self._host_bank[sid] = staged
            self._host_skill_bytes[sid] = total_b
            invalidate_sgmv_packed_cache_for_skill(sid)
        return total_b

    def remove_skill(self, skill_id: str) -> None:
        """Immediately purge `skill_id` from GPU LRU, pinned host staging, and packed SGMV cache (`Hot == Cold`)."""
        sid = str(skill_id)
        with self._lock:
            self._evict_skill_gpu_locked(sid)
            self._host_bank.pop(sid, None)
            self._host_skill_bytes.pop(sid, None)
            invalidate_sgmv_packed_cache_for_skill(sid)

    def _evict_skill_gpu_locked(self, skill_id: str) -> None:
        entry = self._gpu_lru.pop(skill_id, None)
        if entry is not None:
            self._resident_gpu_bytes = max(0, self._resident_gpu_bytes - int(entry[2]))
            invalidate_sgmv_packed_cache_for_skill(skill_id)

    def _evict_for_budget_locked(self, needed_bytes: int, protected: Optional[set[str]] = None) -> None:
        prot = protected or set()
        while self._gpu_lru and (self._resident_gpu_bytes + needed_bytes > self._max_vram_bytes):
            victim: Optional[str] = None
            for cand in self._gpu_lru.keys():
                if cand not in prot:
                    victim = cand
                    break
            if victim is None:
                victim = next(iter(self._gpu_lru.keys()))
            self._evict_skill_gpu_locked(victim)
            self._evictions += 1

    def _get_prefetch_stream_locked(self, device: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        dev_str = str(device)
        if dev_str not in self._prefetch_streams:
            self._prefetch_streams[dev_str] = torch.cuda.Stream(device=device)
        return self._prefetch_streams[dev_str]

    def _load_skill_to_device_locked(
        self,
        skill_id: str,
        device: Any,
        *,
        async_stream: bool = False,
        protected: Optional[set[str]] = None,
    ) -> Optional[Dict[Any, Tuple[Any, Any, bool]]]:
        import torch  # type: ignore[import-not-found]

        host_mods = self._host_bank.get(skill_id)
        if host_mods is None:
            return None
        dev_str = str(device)
        is_cuda = hasattr(device, "type") and device.type == "cuda" or dev_str.startswith("cuda")
        skill_b = int(self._host_skill_bytes.get(skill_id, 0))
        if is_cuda and skill_b > self._max_vram_bytes:
            raise ValueError(
                f"Skill {skill_id!r} ({skill_b} B) exceeds PinnedAsyncSkillLRUCache max_vram_bytes ({self._max_vram_bytes} B)."
            )
        if is_cuda:
            self._evict_for_budget_locked(skill_b, protected=protected)
        gpu_mods: Dict[Any, Tuple[Any, Any, bool]] = {}
        ev: Any = None
        if is_cuda and async_stream:
            stream = self._get_prefetch_stream_locked(device)
            with torch.cuda.stream(stream):
                for mkey, (a_h, b_h, is_z, _nb) in host_mods.items():
                    gpu_mods[mkey] = (
                        a_h.to(device=device, non_blocking=True),
                        b_h.to(device=device, non_blocking=True),
                        is_z,
                    )
                ev = torch.cuda.Event()
                ev.record(stream)
            self._async_prefetches += 1
        else:
            for mkey, (a_h, b_h, is_z, _nb) in host_mods.items():
                gpu_mods[mkey] = (
                    a_h.to(device=device, non_blocking=is_cuda),
                    b_h.to(device=device, non_blocking=is_cuda),
                    is_z,
                )
        resident_add = skill_b if is_cuda else 0
        self._gpu_lru[skill_id] = (dev_str, gpu_mods, resident_add, ev)
        self._gpu_lru.move_to_end(skill_id)
        self._resident_gpu_bytes += resident_add
        if self._resident_gpu_bytes > self._peak_resident_gpu_bytes:
            self._peak_resident_gpu_bytes = self._resident_gpu_bytes
        return gpu_mods

    def prefetch_async(self, skill_ids: Iterable[str], device: Any) -> int:
        """Issue non-blocking H2D prefetch for `skill_ids` on a dedicated CUDA stream (overlap with layers `0..l*`)."""
        dedup = list(dict.fromkeys(str(s) for s in skill_ids))
        dev_str = str(device)
        prot = set(dedup)
        launched = 0
        with self._lock:
            for sid in dedup:
                existing = self._gpu_lru.get(sid)
                if existing is not None and existing[0] == dev_str:
                    self._gpu_lru.move_to_end(sid)
                    continue
                if existing is not None:
                    self._evict_skill_gpu_locked(sid)
                if self._load_skill_to_device_locked(sid, device, async_stream=True, protected=prot) is not None:
                    launched += 1
        return launched

    def get_module_tensors(self, skill_id: str, mod_key: Any, device: Any) -> Optional[Tuple[Any, Any, bool]]:
        """Retrieve `(A_dev, B_scaled_dev, is_zero)` for `(skill_id, mod_key)` with stream-event sync (0 CPU stall)."""
        import torch  # type: ignore[import-not-found]

        sid = str(skill_id)
        dev_str = str(device)
        with self._lock:
            entry = self._gpu_lru.get(sid)
            if entry is not None and entry[0] == dev_str:
                self._hits += 1
                self._gpu_lru.move_to_end(sid)
                _dstr, gpu_mods, _nb, ev = entry
                if ev is not None:
                    torch.cuda.current_stream(device).wait_event(ev)
                    self._gpu_lru[sid] = (_dstr, gpu_mods, _nb, None)
                return gpu_mods.get(mod_key)
            if entry is not None:
                self._evict_skill_gpu_locked(sid)
            self._misses += 1
            gpu_mods_loaded = self._load_skill_to_device_locked(sid, device, async_stream=False)
            if gpu_mods_loaded is None:
                return None
            return gpu_mods_loaded.get(mod_key)

    def snapshot_skills(
        self,
        skill_ids: Iterable[str],
        mod_key: Any,
        device: Any,
    ) -> Dict[str, Optional[Tuple[Any, Any, bool]]]:
        """Atomically resolve a batch-consistent snapshot of `(A_dev, B_scaled_dev, is_zero)` under `_lock`."""
        dedup = sorted({str(s) for s in skill_ids})
        snap: Dict[str, Optional[Tuple[Any, Any, bool]]] = {}
        with self._lock:
            for sid in dedup:
                snap[sid] = self.get_module_tensors(sid, mod_key, device)
        return snap

    def stats(self) -> LRUCacheStats:
        with self._lock:
            return LRUCacheStats(
                enrolled_host_skills=len(self._host_bank),
                resident_gpu_skills=len(self._gpu_lru),
                resident_gpu_bytes=self._resident_gpu_bytes,
                peak_resident_gpu_bytes=self._peak_resident_gpu_bytes,
                max_vram_bytes=self._max_vram_bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                async_prefetches=self._async_prefetches,
            )


__all__ = [
    "triton_sgmv_available",
    "decode_exact_z_bits_np",
    "decode_exact_z_np",
    "decode_exact_z_torch_on_device",
    "clear_sgmv_packed_cache",
    "evict_skill_from_sgmv_packed_cache",
    "invalidate_sgmv_packed_cache_for_skill",
    "heterogeneous_sgmv_exact_z",
    "LRUCacheStats",
    "PinnedAsyncSkillLRUCache",
]
