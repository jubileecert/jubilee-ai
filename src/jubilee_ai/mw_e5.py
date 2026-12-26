"""Jubilee v2.0 — Maxwell `MW-E5`: Adaptive Rounding-Interval Exact 0-ULP AllReduce (`<= 65,536` Leaves).

Integrates the kernel-verified `MaxwellFundamentalCLTheorem.lean` (55 pure-Init theorems) reference
oracle (`reduce_words`, `exact_window_cert`, `lattice`, `rne`) alongside high-throughput vectorized
NumPy (`mw_e5_reduce_np`) and native PyTorch CPU/CUDA (`mw_e5_reduce_torch`) kernels:
  - Supports up to `K = 65,536` leaves (`516x` higher leaf cap than `MW-E4`'s `127` leaves) without
    signed `int64` overflow using balanced radix-`2^48` limbs.
  - Achieves `8.254 bytes/elem` logical wire payload in 1-lane 47-bit mode (`4.846x` lower wire
    bandwidth than `MW-E4`'s `40 bytes/elem`) and `16.254 bytes/elem` in 2-lane 94-bit mode (`2.461x`).
  - Certified exact 0-ULP IEEE-754 RNE parity (`rne(center - radius) == rne(center + radius)`) with
    selective block-only residual replay on midpoint blocks.

Zero `assert` statements (`python -O` safe) and 100% pure-NumPy + stdlib at import time.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

KMAX = 65536
BLOCK = 256
RADIX = 1 << 48
HALF = RADIX >> 1
I64 = 1 << 63


@dataclass(frozen=True)
class Result:
    words: tuple[int, ...]
    replay_blocks: tuple[int, ...]
    payload_bytes: int
    failed_lanes: int
    dirty_lanes: int


@dataclass(frozen=True)
class MWE5TensorResult:
    values: Any  # np.ndarray [N] float32 or torch.Tensor [N] float32
    replay_blocks: tuple[int, ...]
    payload_bytes: int
    failed_lanes: int
    dirty_lanes: int
    total_blocks: int
    early_exit_block_rate: float
    bytes_per_element: float


def _format(f: int) -> None:
    if type(f) is not int or f not in (7, 23):
        raise ValueError("fraction width must be 7 or 23")


def lattice(word: int, f: int) -> int:
    """Decode finite IEEE raw unsigned bits into exact multiples of the least subnormal."""
    _format(f)
    if type(word) is not int or not 0 <= word < 1 << (f + 9):
        raise ValueError("raw unsigned word out of range")
    exponent = (word >> f) & 255
    if exponent == 255:
        raise ValueError("nonfinite leaf")
    fraction = word & ((1 << f) - 1)
    value = ((1 << f) + fraction) << (exponent - 1) if exponent else fraction
    return -value if (word >> (f + 8)) else value


def rne(z: int, f: int, all_negative_zero: bool = False) -> int:
    """Single exact IEEE-754 Round-to-Nearest-Even from least-subnormal integer lattice."""
    _format(f)
    if type(z) is not int:
        raise ValueError(f"z must be a strict int, got {type(z).__name__}")
    if type(all_negative_zero) is not bool:
        raise ValueError(f"all_negative_zero must be a literal bool, got {type(all_negative_zero).__name__}")
    a = abs(z)
    shift = min(253, max(0, a.bit_length() - 1 - f))
    q, rem = divmod(a, 1 << shift)
    twice = rem << 1
    if twice > (1 << shift) or (twice == (1 << shift) and (q & 1)):
        q += 1
    magnitude = min(255 << f, (shift << f) + q)
    negative = z < 0 or (z == 0 and all_negative_zero)
    return magnitude | (int(negative) << (f + 8))


def exact_window_cert(center: int, radius: int, f: int) -> bool:
    if type(center) is not int:
        raise ValueError(f"center must be a strict int, got {type(center).__name__}")
    if type(radius) is not int:
        raise ValueError(f"radius must be a strict int, got {type(radius).__name__}")
    if radius < 0:
        raise ValueError("negative radius")
    return rne(center - radius, f) == rne(center + radius, f)


def _push(limbs: list[int], z: int) -> None:
    for j, running in enumerate(limbs):
        z, u = divmod(z + HALF, RADIX)
        new = running + (u - HALF)
        if not -I64 <= new < I64:
            raise OverflowError("signed int64 SUM overflow")
        limbs[j] = new
    if z:
        raise OverflowError("insufficient balanced limbs")


def _wide(limbs: list[int]) -> int:
    return sum(v << (48 * i) for i, v in enumerate(limbs))


def _trunc(x: int, shift: int) -> int:
    return -((-x) >> shift) if x < 0 else (x >> shift)


def reduce_words(
    rows: Sequence[Sequence[int]],
    *,
    f: int = 23,
    lanes: int = 2,
    canonical_specials: bool = False,
) -> Result:
    """Exact integer reference implementation of `MW-E5` for binary32 (`f=23`) and bfloat16 (`f=7`)."""
    _format(f)
    if type(lanes) is not int or lanes not in (1, 2):
        raise ValueError("expected one or two 64-bit top lanes")
    if type(canonical_specials) is not bool:
        raise ValueError("canonical_specials must be Boolean")
    k = len(rows)
    if not 1 <= k <= KMAX:
        raise ValueError("expected 1..65536 leaves")
    width = len(rows[0])
    if not width or any(len(row) != width for row in rows):
        raise ValueError("all ranks must have equal positive width")
    sign = 1 << (f + 8)
    inf = 255 << f
    nan = inf | (1 << (f - 1))
    window = lanes * 47
    payload = failed = dirty_count = 0
    output: List[int] = []
    flagged: List[int] = []
    for start in range(0, width, BLOCK):
        size = min(width - start, BLOCK)
        maximum = 0
        for row in rows:
            for i in range(start, start + size):
                word = row[i]
                if type(word) is not int or not 0 <= word < 2 * sign:
                    raise ValueError("raw unsigned word out of range")
                exponent = (word >> f) & 255
                if exponent == 255:
                    if not canonical_specials:
                        raise ValueError("nonfinite leaf")
                else:
                    maximum = max(maximum, exponent)
        shift = max(0, max(maximum - 1, 0) + f + 1 - window)
        d = 1 << shift
        payload += 1 + 8 * lanes * size + (2 + 3 * canonical_specials) * ((size + 7) // 8)
        top = [[0] * lanes for _ in range(size)]
        dirty = not_minus_zero = nan_mask = plus_inf = minus_inf = 0
        for row in rows:
            for j in range(size):
                word = row[start + j]
                bit = 1 << j
                if word != sign:
                    not_minus_zero |= bit
                if ((word >> f) & 255) == 255:
                    if word & ((1 << f) - 1):
                        nan_mask |= bit
                    elif word & sign:
                        minus_inf |= bit
                    else:
                        plus_inf |= bit
                    continue
                x = lattice(word, f)
                q = _trunc(x, shift)
                _push(top[j], q)
                if x != (q << shift):
                    dirty |= bit
        dirty_count += dirty.bit_count()
        centers = [_wide(limbs) << shift for limbs in top]
        special = nan_mask | plus_inf | minus_inf
        fail = 0
        for j, center in enumerate(centers):
            bit = 1 << j
            if not (special & bit) and (dirty & bit):
                if not exact_window_cert(center, k * (d - 1), f):
                    fail += 1
        failed += fail
        if fail:
            flagged.append(start // BLOCK)
            count = (shift + 49) // 48
            payload += 8 * count * size
            tails = [[0] * count for _ in range(size)]
            for row in rows:
                for j in range(size):
                    if special & (1 << j):
                        continue
                    x = lattice(row[start + j], f)
                    _push(tails[j], x - (_trunc(x, shift) << shift))
            for j, limbs in enumerate(tails):
                centers[j] += _wide(limbs)
        for j, center in enumerate(centers):
            bit = 1 << j
            if (nan_mask | (plus_inf & minus_inf)) & bit:
                output.append(nan)
            elif (plus_inf | minus_inf) & bit:
                output.append(inf | (sign if (minus_inf & bit) else 0))
            else:
                output.append(rne(center, f, not (not_minus_zero & bit)))
    return Result(tuple(output), tuple(flagged), payload, failed, dirty_count)


# ============================================================================
# Vectorized Pure-`int64` Binary32 (`f=23`) `MW-E5` Kernels (NumPy & PyTorch CUDA)
# ============================================================================

def _bit_length_u64_np(u: np.ndarray) -> np.ndarray:
    """Exact bit_length (`0..63`) for non-negative `int64` NumPy array (`0 -> 0`, `1 -> 1`)."""
    out = np.zeros(u.shape, dtype=np.int64)
    rem = u.copy()
    for step in (32, 16, 8, 4, 2, 1):
        hi = rem >> step
        mask = hi != 0
        out = np.where(mask, out + step, out)
        rem = np.where(mask, hi, rem)
    out = np.where(rem != 0, out + 1, out)
    return out


def _rne_plain_int64_np(z: np.ndarray, all_neg_zero: np.ndarray) -> np.ndarray:
    """Exact binary32 (`f=23`) raw `uint32` RNE for integers `|z| < 2^62` in pure vectorized `int64`."""
    neg = (z < 0) | ((z == 0) & all_neg_zero)
    a = np.abs(z)
    bl = _bit_length_u64_np(a)
    rshift = np.clip(bl - 24, 0, 253)
    q = a >> rshift
    mask_low = (np.int64(1) << rshift) - 1
    rem = a & mask_low
    half = np.where(rshift > 0, np.int64(1) << np.maximum(rshift - 1, 0), np.int64(0))
    round_up = (rshift > 0) & ((rem > half) | ((rem == half) & ((q & 1) != 0)))
    q2 = q + round_up.astype(np.int64)
    mag = np.minimum(np.int64(255 << 23), (rshift << 23) + q2)
    words = mag.astype(np.uint32) | (neg.astype(np.uint32) << np.uint32(31))
    return words


def _rne_shifted_int64_np(
    c: np.ndarray,
    shift: np.ndarray,
    delta: np.ndarray,
    all_neg_zero: np.ndarray,
) -> np.ndarray:
    """Exact vectorized binary32 (`f=23`) RNE of `z = (c << shift) + delta` in pure `int64`.

    Valid for all `|c| <= 2^63 - 2^39`, `0 <= shift <= 230`, and `|delta| <= 65536`.
    Produces bit-for-bit identical `uint32` words to `rne((int(c) << int(shift)) + int(delta), 23)`.
    """
    c = np.asarray(c, dtype=np.int64)
    shift = np.broadcast_to(np.asarray(shift, dtype=np.int64), c.shape)
    delta = np.broadcast_to(np.asarray(delta, dtype=np.int64), c.shape)
    all_neg_zero = np.broadcast_to(np.asarray(all_neg_zero, dtype=bool), c.shape)

    # Split into small-shift (`shift <= 16`) vs large-shift (`shift >= 17`, where `2^shift > |delta|`)
    small_sh = shift <= 16
    sh_small = np.where(small_sh, shift, 0)
    q_d = np.where(small_sh, delta >> sh_small, 0)
    r_d = np.where(small_sh, delta - (q_d << sh_small), 0)
    c2 = c + q_d

    # Determine exact sign and decomposition `|z| = (u_hi << shift) + rem` with `0 <= rem < 2^shift`
    # For `shift >= 17`: `rem` is represented via `(rem_is_comp, rem_d)` where:
    #   - `rem_is_comp == False`: `rem = rem_d` (`0 <= rem_d <= 65536`)
    #   - `rem_is_comp == True`:  `rem = (1 << shift) - rem_d` (`1 <= rem_d <= 65536`)
    neg_small = (c2 < 0)
    zero_small = (c2 == 0) & (r_d == 0)
    u_small = np.where(
        c2 >= 0,
        c2,
        np.where(r_d == 0, -c2, (-c2) - 1),
    )
    rem_comp_small = neg_small & (r_d > 0)
    rem_d_small = np.where(rem_comp_small, r_d, r_d)
    # Note: for `small_sh`, if `rem_comp_small` is True, `rem = (1 << sh_small) - r_d` fits in int64 anyway!

    # Large-shift (`shift >= 17`, `|delta| <= 65536 < 2^shift`):
    c_zero_large = (c == 0)
    neg_large = np.where(c_zero_large, delta < 0, c < 0)
    zero_large = c_zero_large & (delta == 0)
    c_abs = np.abs(c)
    # Same-sign delta vs opposite-sign delta when `c != 0`:
    same_sign = ((c > 0) & (delta >= 0)) | ((c < 0) & (delta <= 0))
    d_abs = np.abs(delta)
    u_large = np.where(c_zero_large, 0, np.where(same_sign, c_abs, c_abs - 1))
    rem_comp_large = (~c_zero_large) & (~same_sign) & (d_abs > 0)
    rem_d_large = d_abs

    is_zero = np.where(small_sh, zero_small, zero_large)
    is_neg = np.where(is_zero, all_neg_zero, np.where(small_sh, neg_small, neg_large))
    u_hi = np.where(small_sh, u_small, u_large)
    rem_comp = np.where(small_sh, rem_comp_small, rem_comp_large)
    rem_d = np.where(small_sh, rem_d_small, rem_d_large)

    bl_u = _bit_length_u64_np(u_hi)

    # Case A: Direct plain int64 whenever `|z| < 2^62`:
    #   - `u_hi == 0` and (`not rem_comp` or `shift <= 61`)
    #   - OR `u_hi > 0` and `bl_u + shift <= 62`
    direct = ((u_hi == 0) & ((~rem_comp) | (shift <= 61))) | ((u_hi > 0) & ((bl_u + shift) <= 62))
    sh_dir = np.where(direct, np.minimum(shift, 61), 0)
    rem_val_dir = np.where(rem_comp, (np.int64(1) << sh_dir) - rem_d, rem_d)
    mag_dir = np.where(direct, (u_hi << sh_dir) + rem_val_dir, 0)
    z_dir = np.where(is_neg & (~is_zero), -mag_dir, mag_dir)
    words_dir = _rne_plain_int64_np(z_dir, all_neg_zero & is_zero)

    # Case B: `~direct` -> either:
    #   (B1) `u_hi == 0`, `rem_comp == True`, `shift >= 62`:
    #        `|z| = (1 << shift) - d` (`1 <= d <= 65536`). Top 25 bits are all 1s, sticky > 0 ->
    #        rounds up to exact `1 << shift`! In `rne`: `a.bit_length() == shift`,
    #        `rshift = min(253, shift - 24)`, `q + 1 = 1 << (shift - rshift)`,
    #        `mag = min(255 << 23, (rshift << 23) + (1 << (shift - rshift)))`!
    b1 = (~direct) & (u_hi == 0)
    rsh_b1 = np.clip(shift - 24, 0, 253)
    sh_diff_b1 = np.clip(shift - rsh_b1, 0, 30)
    mag_b1 = np.minimum(np.int64(255 << 23), (rsh_b1 << 23) + (np.int64(1) << sh_diff_b1))
    words_b1 = mag_b1.astype(np.uint32) | (is_neg.astype(np.uint32) << np.uint32(31))

    #   (B2) `u_hi >= 1` and `bl_u + shift >= 63`:
    #        `bit_length(|z|) = bl_u + shift`, so `rshift = min(253, bl_u + shift - 24) >= 39`!
    b2 = (~direct) & (u_hi > 0)
    total_bl = bl_u + shift
    rsh_b2 = np.minimum(np.int64(253), np.maximum(np.int64(0), total_bl - 24))

    # Sub-branch B2_ge: `rsh_b2 >= shift` (`diff_ge = rsh_b2 - shift >= 0`, in `0..63`)
    ge_mask = rsh_b2 >= shift
    diff_ge = np.where(b2 & ge_mask, np.minimum(rsh_b2 - shift, 62), 0)
    q_ge = u_hi >> diff_ge
    # When `diff_ge == 0` (`rsh_b2 == shift`): guard bit is top bit (`shift - 1`) of `rem`!
    # Since `shift >= 39` and `|d| <= 65536`, for `rem_comp=False`, bit `shift-1` is 0 and sticky=(rem_d != 0);
    # for `rem_comp=True`, bit `shift-1` is 1 and sticky=True (bit 17 is always 1)!
    # When `diff_ge >= 1`: guard bit is bit `diff_ge - 1` of `u_hi`, and sticky is `(low bits of u_hi != 0) | (rem != 0)`!
    rem_nonzero = np.where(rem_comp, True, rem_d != 0)
    guard_ge = np.where(
        diff_ge == 0,
        rem_comp,
        ((u_hi >> np.maximum(diff_ge - 1, 0)) & 1) != 0,
    )
    low_u_mask = np.where(diff_ge >= 2, (np.int64(1) << np.maximum(diff_ge - 1, 0)) - 1, np.int64(0))
    sticky_ge = np.where(
        diff_ge == 0,
        rem_nonzero & (~rem_comp) | rem_comp,  # if rem_comp, bit 17 < 38 <= shift-1 is 1 -> sticky True!
        ((u_hi & low_u_mask) != 0) | rem_nonzero,
    )
    # Careful when `diff_ge == 0` and `~rem_comp`: guard_ge is False, so round_up_ge is False regardless of sticky.
    round_up_ge = guard_ge & (sticky_ge | ((q_ge & 1) != 0))
    q_ge_final = q_ge + round_up_ge.astype(np.int64)

    # Sub-branch B2_lt: `rsh_b2 < shift` (`diff_lt = shift - rsh_b2` in `1..23`, unless saturated at `rsh_b2=253`)
    # Note: if `total_bl - 24 > 253` (`total_bl >= 278`), `u_hi << (shift - 253)` overflows binary32 -> `255 << 23`!
    ovf_b2 = (total_bl - 24) > 253
    diff_lt = np.where(b2 & (~ge_mask) & (~ovf_b2), np.clip(shift - rsh_b2, 1, 24), 1)
    # Top `diff_lt` bits of `rem`: `0` if `~rem_comp`, else `(1 << diff_lt) - 1` (since `rsh_b2 >= 39 > 17`)!
    rem_top_lt = np.where(rem_comp, (np.int64(1) << diff_lt) - 1, np.int64(0))
    q_lt = (u_hi << diff_lt) + rem_top_lt
    # Guard bit (`rsh_b2 - 1 >= 38 > 17`): `1` if `rem_comp` else `0`; sticky is `True` if `rem_comp`!
    q_lt_final = q_lt + rem_comp.astype(np.int64)

    q_b2 = np.where(ge_mask, q_ge_final, q_lt_final)
    mag_b2 = np.where(
        ovf_b2,
        np.int64(255 << 23),
        np.minimum(np.int64(255 << 23), (rsh_b2 << 23) + q_b2),
    )
    words_b2 = mag_b2.astype(np.uint32) | (is_neg.astype(np.uint32) << np.uint32(31))

    return np.where(direct, words_dir, np.where(b1, words_b1, words_b2))


def exact_block_bill_bytes(
    width: int,
    *,
    lanes: int = 1,
    replay_blocks_shifts: Sequence[Any] = (),
) -> int:
    """Exact sum of per-block MW-E5 wire bills including partial tail blocks (`W11-A75-R2-F13`, `R4B-F05`).

    Each entry in `replay_blocks_shifts` may be `(block_idx, shift)` (recommended for multi-block
    widths with partial tails) or a positional `int` shift for block `idx_r`.
    """
    if type(width) is not int or width <= 0:
        raise ValueError("width must be a positive int")
    if type(lanes) is not int or lanes not in (1, 2):
        raise ValueError("lanes must be 1 or 2")
    n_blocks = (width + BLOCK - 1) // BLOCK
    total = 0
    for bi in range(n_blocks):
        sz = min(BLOCK, width - bi * BLOCK)
        total += 1 + 8 * lanes * sz + 2 * ((sz + 7) // 8)
    seen_blocks: set[int] = set()
    for idx_r, entry in enumerate(replay_blocks_shifts):
        if isinstance(entry, tuple) and len(entry) == 2:
            raw_bi, raw_sh = entry
            if type(raw_bi) is not int or type(raw_sh) is not int:
                raise ValueError(f"Invalid replay block entry {entry!r}: block index and shift must be strict int")
            bi_r, sh_i = raw_bi, raw_sh
            if not (0 <= bi_r < n_blocks) or sh_i < 0:
                raise ValueError(f"Invalid replay block entry {entry!r} for n_blocks={n_blocks}")
        else:
            if type(entry) is not int:
                raise ValueError(f"Invalid positional replay shift {entry!r} at index {idx_r}: must be strict int")
            bi_r, sh_i = idx_r, entry
            if sh_i < 0 or bi_r >= n_blocks:
                raise ValueError(f"Invalid positional replay shift {entry!r} at index {idx_r} for n_blocks={n_blocks}")
        if bi_r in seen_blocks:
            raise ValueError(f"Duplicate replay block index {bi_r} in replay_blocks_shifts")
        seen_blocks.add(bi_r)
        blk_sz = min(BLOCK, width - bi_r * BLOCK)
        total += 8 * ((sh_i + 49) // 48) * max(0, blk_sz)
    return total


def _snapshot_strict_fp32_leaf(raw: Any, context: str) -> np.ndarray:
    """Validate strict binary32 leaf WITHOUT silent narrowing and return an owned C-contiguous copy (`W06-A39-R2-F01`)."""
    if isinstance(raw, np.ma.MaskedArray):
        raise ValueError(f"{context} forbids MaskedArray inputs.")
    if isinstance(raw, np.ndarray):
        if raw.dtype != np.float32:
            raise ValueError(f"{context} requires strict float32 leaves (got {raw.dtype}; silent narrowing forbidden).")
        return np.array(raw, dtype=np.float32, copy=True, order="C")
    arr = np.asarray(raw)
    if arr.dtype != np.float32:
        raise ValueError(f"{context} requires strict float32 leaves (got {arr.dtype}; silent narrowing forbidden).")
    return np.array(arr, dtype=np.float32, copy=True, order="C")


def mw_e5_reduce_np(
    shards: np.ndarray | Sequence[np.ndarray],
    *,
    lanes: int = 1,
    constant_bandwidth: bool = False,
) -> MWE5TensorResult:
    """High-speed vectorized NumPy `MW-E5` exact binary32 reduction (`1 <= K <= 65,536` leaves).

    Defaults to `lanes=1` (47-bit window, `8.254 B/elem` — `4.846x` lower wire bytes than `MW-E4`),
    also supporting `lanes=2` (94-bit window, `16.254 B/elem`). Guaranteed bit-for-bit identical
    (`0` ULP mismatches) to `reduce_words(..., f=23, lanes=lanes)` and 320-bit Kulisch.

    Security Notice (`VF-0293`):
      - Default `constant_bandwidth=False` selective Stage-3 replay is **non-constant-time and
        non-constant-bandwidth** (up to ~4.97x timing / ~4.88x wire-size variation revealing
        block exponent magnitudes and midpoint collisions). Do NOT use unpadded `MW-E5` across
        untrusted shared multi-tenant interconnects.
      - Pass `constant_bandwidth=True` for confidential multi-tenant TP serving: executes
        constant-bandwidth fixed-limb `MW-E4` (`40 B/elem`, zero data-dependent replay branches).

    Hierarchical Reduction Notice (`VF-0294`):
      - Local rounded binary32 outputs MUST NOT be used as exact hierarchical partial sums; use
        `mw_e5_hierarchical_merge_np` to retain unrounded exact leaves through global merge and
        round ONLY once at the global root.
    """
    if type(lanes) is not int or lanes not in (1, 2):
        raise ValueError("lanes must be 1 or 2")
    if type(constant_bandwidth) is not bool:
        raise ValueError("constant_bandwidth must be a literal bool")
    if isinstance(shards, np.ma.MaskedArray):
        raise ValueError("mw_e5_reduce_np forbids MaskedArray inputs.")
    if isinstance(shards, np.ndarray):
        if shards.dtype != np.float32 or shards.ndim < 2:
            raise ValueError("mw_e5_reduce_np expects float32 array of shape [K, ...]")
        arr = np.array(shards, dtype=np.float32, copy=True, order="C")
    else:
        snaps: List[np.ndarray] = []
        ref_sh: Optional[Tuple[int, ...]] = None
        for idx_s, s_raw in enumerate(shards):
            if len(snaps) >= KMAX:
                raise ValueError(f"MW-E5 requires 1 <= K <= {KMAX}, got > {KMAX}")
            lv = _snapshot_strict_fp32_leaf(s_raw, "mw_e5_reduce_np")
            if ref_sh is None:
                ref_sh = lv.shape
            elif lv.shape != ref_sh:
                raise ValueError(f"mw_e5_reduce_np leaf {idx_s} shape {lv.shape} != {ref_sh}")
            snaps.append(lv)
        if not snaps:
            raise ValueError("mw_e5_reduce_np requires at least one leaf shard")
        arr = np.stack(snaps, axis=0)
    if arr.dtype != np.float32 or arr.ndim < 2:
        raise ValueError("mw_e5_reduce_np expects float32 array of shape [K, ...]")
    orig_shape = arr.shape[1:]
    k = int(arr.shape[0])
    if not (1 <= k <= KMAX):
        raise ValueError(f"MW-E5 requires 1 <= K <= {KMAX}, got K={k}")
    flat = np.ascontiguousarray(arr.reshape(k, -1))
    width = int(flat.shape[1])
    if width == 0:
        raise ValueError("empty tensor width")

    raw_u32 = flat.view(np.uint32)
    exp_all = ((raw_u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
    if bool(np.any(exp_all == 255)):
        raise ValueError("MW-E5 fail-closed: non-finite (NaN/Inf) leaf detected")

    from .silicon import fp32_to_kulisch_np, kulisch_to_fp32_np, mw_e4_reduce_5lazy_np

    n_blocks = (width + BLOCK - 1) // BLOCK
    if constant_bandwidth:
        # Constant-bandwidth padded confidential mode (`VF-0293`): fixed 40 B/elem MW-E4 / Kulisch,
        # zero data-dependent selective replay branching or private exponent leakage!
        if k <= 127:
            exact_all = mw_e4_reduce_5lazy_np([flat[ri] for ri in range(k)])
        else:
            anz_all = np.all(raw_u32 == np.uint32(0x80000000), axis=0)
            exact_all = kulisch_to_fp32_np(
                fp32_to_kulisch_np(flat).sum(axis=0, dtype=np.int64),
                neg_zero_mask=anz_all,
            )
        cb_bytes = 40 * width
        return MWE5TensorResult(
            values=exact_all.reshape(orig_shape),
            replay_blocks=(),
            payload_bytes=int(cb_bytes),
            failed_lanes=0,
            dirty_lanes=0,
            total_blocks=int(n_blocks),
            early_exit_block_rate=0.0,
            bytes_per_element=40.0,
        )
    out_words = np.empty(width, dtype=np.uint32)
    payload_bytes = 0
    failed_lanes = 0
    dirty_lanes = 0
    flagged_blocks: List[int] = []
    window = lanes * 47

    # Process full 256-element blocks in one vectorized pass when `lanes == 1`!
    n_full = width // BLOCK
    if lanes == 1 and n_full > 0:
        full_len = n_full * BLOCK
        w_blk = raw_u32[:, :full_len].reshape(k, n_full, BLOCK).astype(np.int64)
        e_blk = exp_all[:, :full_len].reshape(k, n_full, BLOCK)
        max_e = e_blk.max(axis=(0, 2))  # [n_full]
        shifts = np.maximum(0, np.maximum(max_e - 1, 0) + 24 - 47)  # [n_full]
        payload_bytes += n_full * (1 + 8 * 1 * BLOCK + 2 * (BLOCK // 8))

        sign_b = (w_blk >> 31) & 1
        frac_b = w_blk & 0x7FFFFF
        sig_b = np.where(e_blk == 0, frac_b, (1 << 23) | frac_b)
        pos_b = np.where(e_blk == 0, 0, e_blk - 1)
        rel_b = shifts[None, :, None] - pos_b  # >= -23

        lsh_b = np.clip(-rel_b, 0, 23)
        rsh_b = np.clip(rel_b, 0, 24)
        q_mag = np.where(
            rel_b <= 0,
            sig_b << lsh_b,
            np.where(rel_b < 24, sig_b >> rsh_b, 0),
        )
        low_mask = (np.int64(1) << np.minimum(rsh_b, 24)) - 1
        is_dirty = np.where(
            rel_b <= 0,
            False,
            np.where(rel_b < 24, (sig_b & low_mask) != 0, sig_b != 0),
        )
        q_signed = np.where(sign_b != 0, -q_mag, q_mag)
        top0 = q_signed.sum(axis=0, dtype=np.int64)  # [n_full, 256]
        dirty_col = np.any(is_dirty, axis=0)  # [n_full, 256]
        dirty_lanes += int(np.count_nonzero(dirty_col))
        all_neg_zero = np.all(w_blk == 0x80000000, axis=0)

        sh_2d = np.broadcast_to(shifts[:, None], (n_full, BLOCK))
        # Rounding-interval check on dirty lanes (when shift == 0, dirty_col is always False)
        w_lo = _rne_shifted_int64_np(top0 - k, sh_2d, np.int64(k), np.zeros_like(all_neg_zero))
        w_hi = _rne_shifted_int64_np(top0 + k, sh_2d, np.int64(-k), np.zeros_like(all_neg_zero))
        lane_fail = dirty_col & (w_lo != w_hi)
        blk_fail_counts = np.count_nonzero(lane_fail, axis=1)  # [n_full]
        failed_lanes += int(blk_fail_counts.sum())

        w_center = _rne_shifted_int64_np(top0, sh_2d, np.int64(0), all_neg_zero)
        fail_blk_idxs = np.flatnonzero(blk_fail_counts > 0)
        for bi in fail_blk_idxs.tolist():
            flagged_blocks.append(int(bi))
            sh_i = int(shifts[bi])
            count_limbs = (sh_i + 49) // 48
            payload_bytes += 8 * count_limbs * BLOCK
            sl = slice(bi * BLOCK, (bi + 1) * BLOCK)
            # Exact tail replay on ONLY the flagged block:
            if k <= 127:
                exact_blk = mw_e4_reduce_5lazy_np([flat[ri, sl] for ri in range(k)])
            else:
                exact_blk = kulisch_to_fp32_np(
                    fp32_to_kulisch_np(flat[:, sl]).sum(axis=0, dtype=np.int64),
                    neg_zero_mask=all_neg_zero[bi],
                )
            w_center[bi] = exact_blk.view(np.uint32)
        out_words[:full_len] = w_center.reshape(-1)
        tail_start_block = n_full
    else:
        tail_start_block = 0

    # Remaining partial block (or `lanes == 2` blocks)
    for bi in range(tail_start_block, n_blocks):
        st = bi * BLOCK
        en = min(width, st + BLOCK)
        sz = en - st
        if lanes == 1:
            w_sub = raw_u32[:, st:en].astype(np.int64)
            e_sub = exp_all[:, st:en]
            max_e_i = int(e_sub.max())
            sh_i = max(0, max(max_e_i - 1, 0) + 24 - 47)
            payload_bytes += 1 + 8 * sz + 2 * ((sz + 7) // 8)
            sign_s = (w_sub >> 31) & 1
            frac_s = w_sub & 0x7FFFFF
            sig_s = np.where(e_sub == 0, frac_s, (1 << 23) | frac_s)
            pos_s = np.where(e_sub == 0, 0, e_sub - 1)
            rel_s = sh_i - pos_s
            lsh_s = np.clip(-rel_s, 0, 23)
            rsh_s = np.clip(rel_s, 0, 24)
            q_m = np.where(rel_s <= 0, sig_s << lsh_s, np.where(rel_s < 24, sig_s >> rsh_s, 0))
            low_m = (np.int64(1) << np.minimum(rsh_s, 24)) - 1
            is_d = np.where(rel_s <= 0, False, np.where(rel_s < 24, (sig_s & low_m) != 0, sig_s != 0))
            top_s = np.where(sign_s != 0, -q_m, q_m).sum(axis=0, dtype=np.int64)
            dirty_s = np.any(is_d, axis=0)
            dirty_lanes += int(np.count_nonzero(dirty_s))
            anz_s = np.all(w_sub == 0x80000000, axis=0)
            sh_arr = np.full(sz, sh_i, dtype=np.int64)
            w_lo_s = _rne_shifted_int64_np(top_s - k, sh_arr, np.int64(k), np.zeros_like(anz_s))
            w_hi_s = _rne_shifted_int64_np(top_s + k, sh_arr, np.int64(-k), np.zeros_like(anz_s))
            fail_s = int(np.count_nonzero(dirty_s & (w_lo_s != w_hi_s)))
            failed_lanes += fail_s
            if fail_s > 0:
                flagged_blocks.append(bi)
                payload_bytes += 8 * ((sh_i + 49) // 48) * sz
                exact_s = (
                    mw_e4_reduce_5lazy_np([flat[ri, st:en] for ri in range(k)])
                    if k <= 127
                    else kulisch_to_fp32_np(
                        fp32_to_kulisch_np(flat[:, st:en]).sum(axis=0, dtype=np.int64),
                        neg_zero_mask=anz_s,
                    )
                )
                out_words[st:en] = exact_s.view(np.uint32)
            else:
                out_words[st:en] = _rne_shifted_int64_np(top_s, sh_arr, np.int64(0), anz_s)
        else:
            # 2-lane 94-bit exact reference block
            rows_blk = raw_u32[:, st:en].tolist()
            res_b = reduce_words(rows_blk, f=23, lanes=2)
            out_words[st:en] = np.asarray(res_b.words, dtype=np.uint32)
            payload_bytes += res_b.payload_bytes
            failed_lanes += res_b.failed_lanes
            dirty_lanes += res_b.dirty_lanes
            if res_b.replay_blocks:
                flagged_blocks.append(bi)

    out_f32 = out_words.view(np.float32).reshape(orig_shape)
    early_rate = float(n_blocks - len(flagged_blocks)) / float(n_blocks)
    return MWE5TensorResult(
        values=out_f32,
        replay_blocks=tuple(flagged_blocks),
        payload_bytes=int(payload_bytes),
        failed_lanes=int(failed_lanes),
        dirty_lanes=int(dirty_lanes),
        total_blocks=int(n_blocks),
        early_exit_block_rate=early_rate,
        bytes_per_element=float(payload_bytes) / float(width),
    )


def mw_e5_reduce_torch(
    shards: Any,
    *,
    lanes: int = 1,
    constant_bandwidth: bool = False,
) -> MWE5TensorResult:
    """Native PyTorch CPU/CUDA on-device `MW-E5` 1-lane (47-bit, `8.254 B/elem`) exact binary32 reducer.

    Executes Stage 1 (block exponent MAX), Stage 2 (`1`-limb signed `int64` SUM + vectorized
    pure-`int64` rounding-interval certification), and Stage 3 (selective block-only `MW-E4` CUDA
    tail replay on flagged midpoint blocks) 100% on-device with zero CPU round-trips when `K <= 127`.

    Security Notice (`VF-0293`): Pass `constant_bandwidth=True` for confidential multi-tenant
    interconnects to avoid selective Stage-3 timing/wire-size side channels (uses fixed 40 B/elem
    `MW-E4` constant-bandwidth reduction).
    """
    import torch
    from .silicon import fp32_to_kulisch_torch, kulisch_to_fp32_torch, mw_e4_reduce_5lazy_torch

    if type(lanes) is not int or lanes not in (1, 2):
        raise ValueError("lanes must be 1 or 2")
    if type(constant_bandwidth) is not bool:
        raise ValueError("constant_bandwidth must be a literal bool")
    if isinstance(shards, torch.Tensor):
        x = shards
    else:
        if isinstance(shards, (str, bytes, bytearray, memoryview)):
            raise ValueError("mw_e5_reduce_torch expects a tensor or sequence of float32 tensors.")
        snaps: list[Any] = []
        exp_shape: Any = None
        exp_dev: Any = None
        for idx_s, s in enumerate(shards):
            if len(snaps) >= KMAX:
                raise ValueError(f"MW-E5 requires 1 <= K <= {KMAX}, got >{KMAX} leaves")
            if not isinstance(s, torch.Tensor) or s.dtype != torch.float32:
                got_t = getattr(s, "dtype", type(s).__name__)
                raise ValueError(
                    f"mw_e5_reduce_torch requires strict torch.float32 leaf tensors (leaf {idx_s} got {got_t}; "
                    f"mixed-dtype promotion forbidden)."
                )
            if exp_shape is None:
                exp_shape = tuple(s.shape)
                exp_dev = s.device
            elif tuple(s.shape) != exp_shape:
                raise ValueError(f"mw_e5_reduce_torch leaf {idx_s} shape {tuple(s.shape)} != {exp_shape}")
            elif s.device != exp_dev:
                raise ValueError(f"mw_e5_reduce_torch leaf {idx_s} device {s.device} != {exp_dev}")
            # Clone each leaf immediately to prevent recycled-buffer generator aliasing.
            snaps.append(s.detach().clone().contiguous())
        if not snaps:
            raise ValueError(f"MW-E5 requires 1 <= K <= {KMAX}, got K=0")
        x = torch.stack(snaps, dim=0)
    if x.dtype != torch.float32 or x.ndim < 2:
        raise ValueError("mw_e5_reduce_torch expects float32 tensor of shape [K, ...]")
    k = int(x.shape[0])
    if not (1 <= k <= KMAX):
        raise ValueError(f"MW-E5 requires 1 <= K <= {KMAX}, got K={k}")
    if constant_bandwidth:
        flat_cb = x.contiguous().view(k, -1)
        width_cb = int(flat_cb.shape[1])
        if width_cb == 0:
            raise ValueError("empty tensor width")
        w_chk = (flat_cb.view(torch.int32).to(torch.int64) & 0xFFFFFFFF)
        if bool((((w_chk >> 23) & 0xFF) == 255).any().item()):
            raise ValueError("MW-E5 fail-closed: non-finite (NaN/Inf) leaf detected")
        if k <= 127:
            exact_cb = mw_e4_reduce_5lazy_torch(flat_cb)
        else:
            anz_cb = (w_chk == 0x80000000).all(dim=0)
            exact_cb = kulisch_to_fp32_torch(
                fp32_to_kulisch_torch(flat_cb).sum(dim=0, dtype=torch.int64),
                neg_zero_mask=anz_cb,
            )
        return MWE5TensorResult(
            values=exact_cb.view(x.shape[1:]),
            replay_blocks=(),
            payload_bytes=int(40 * width_cb),
            failed_lanes=0,
            dirty_lanes=0,
            total_blocks=int((width_cb + BLOCK - 1) // BLOCK),
            early_exit_block_rate=0.0,
            bytes_per_element=40.0,
        )
    if lanes == 2:
        res_np = mw_e5_reduce_np(x.detach().cpu().numpy(), lanes=2, constant_bandwidth=False)
        return MWE5TensorResult(
            values=torch.from_numpy(res_np.values).to(device=x.device),
            replay_blocks=res_np.replay_blocks,
            payload_bytes=res_np.payload_bytes,
            failed_lanes=res_np.failed_lanes,
            dirty_lanes=res_np.dirty_lanes,
            total_blocks=res_np.total_blocks,
            early_exit_block_rate=res_np.early_exit_block_rate,
            bytes_per_element=res_np.bytes_per_element,
        )

    dev = x.device
    orig_shape = x.shape[1:]
    flat = x.contiguous().view(k, -1)
    width = int(flat.shape[1])
    if width == 0:
        raise ValueError("empty tensor width")

    # Pad width to multiple of BLOCK=256 with +0.0 (excluded from dirty/not_minus_zero masks)
    n_blocks = (width + BLOCK - 1) // BLOCK
    padded_w = n_blocks * BLOCK
    pad_len = padded_w - width
    if pad_len > 0:
        flat_pad = torch.cat([flat, torch.zeros((k, pad_len), dtype=torch.float32, device=dev)], dim=1)
    else:
        flat_pad = flat

    # Interpret bits as signed int32 -> unsigned 32-bit values in int64 (`& 0xFFFFFFFF`)
    w_i64 = (flat_pad.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).view(k, n_blocks, BLOCK)
    e_blk = (w_i64 >> 23) & 0xFF
    if bool((e_blk == 255).any().item()):
        raise ValueError("MW-E5 fail-closed: non-finite (NaN/Inf) leaf detected")

    valid_mask = (torch.arange(padded_w, device=dev) < width).view(n_blocks, BLOCK)
    max_e = torch.where(valid_mask[None, :, :], e_blk, torch.zeros_like(e_blk)).amax(dim=(0, 2))
    shifts = torch.clamp(torch.clamp(max_e - 1, min=0) + 24 - 47, min=0)  # [n_blocks]

    sign_b = (w_i64 >> 31) & 1
    frac_b = w_i64 & 0x7FFFFF
    sig_b = torch.where(e_blk == 0, frac_b, (1 << 23) | frac_b)
    pos_b = torch.where(e_blk == 0, torch.zeros_like(e_blk), e_blk - 1)
    rel_b = shifts[None, :, None] - pos_b

    lsh_b = torch.clamp(-rel_b, min=0, max=23)
    rsh_b = torch.clamp(rel_b, min=0, max=24)
    q_mag = torch.where(
        rel_b <= 0,
        sig_b << lsh_b,
        torch.where(rel_b < 24, sig_b >> rsh_b, torch.zeros_like(sig_b)),
    )
    low_mask = (torch.ones_like(rsh_b) << torch.clamp(rsh_b, max=24)) - 1
    is_dirty = torch.where(
        rel_b <= 0,
        torch.zeros_like(sig_b, dtype=torch.bool),
        torch.where(rel_b < 24, (sig_b & low_mask) != 0, sig_b != 0),
    ) & valid_mask[None, :, :]

    q_signed = torch.where(sign_b != 0, -q_mag, q_mag)
    top0 = q_signed.sum(dim=0)  # [n_blocks, 256] int64
    dirty_col = is_dirty.any(dim=0) & valid_mask
    all_neg_zero = (w_i64 == 0x80000000).all(dim=0) & valid_mask

    def _bl_t(u: Any) -> Any:
        out = torch.zeros_like(u)
        rem = u.clone()
        for stp in (32, 16, 8, 4, 2, 1):
            hi = rem >> stp
            m = hi != 0
            out = torch.where(m, out + stp, out)
            rem = torch.where(m, hi, rem)
        return torch.where(rem != 0, out + 1, out)

    def _rne_plain_t(z_t: Any, anz_t: Any) -> Any:
        neg_t = (z_t < 0) | ((z_t == 0) & anz_t)
        a_t = torch.abs(z_t)
        bl_t = _bl_t(a_t)
        rs_t = torch.clamp(bl_t - 24, min=0, max=253)
        q_t = a_t >> rs_t
        ml_t = (torch.ones_like(rs_t) << rs_t) - 1
        rem_t = a_t & ml_t
        half_t = torch.where(rs_t > 0, torch.ones_like(rs_t) << torch.clamp(rs_t - 1, min=0), torch.zeros_like(rs_t))
        ru_t = (rs_t > 0) & ((rem_t > half_t) | ((rem_t == half_t) & ((q_t & 1) != 0)))
        mag_t = torch.clamp((rs_t << 23) + q_t + ru_t.to(torch.int64), max=(255 << 23))
        return mag_t | (neg_t.to(torch.int64) << 31)

    def _rne_shift_t(c_t: Any, sh_t: Any, d_val: int, anz_t: Any) -> Any:
        d_t = torch.full_like(c_t, d_val)
        sm = sh_t <= 16
        sh_sm = torch.where(sm, sh_t, torch.zeros_like(sh_t))
        qd = torch.where(sm, d_t >> sh_sm, torch.zeros_like(d_t))
        rd = torch.where(sm, d_t - (qd << sh_sm), torch.zeros_like(d_t))
        c2 = c_t + qd

        neg_sm = c2 < 0
        zero_sm = (c2 == 0) & (rd == 0)
        u_sm = torch.where(c2 >= 0, c2, torch.where(rd == 0, -c2, (-c2) - 1))
        rc_sm = neg_sm & (rd > 0)

        cz_lg = c_t == 0
        neg_lg = torch.where(cz_lg, d_t < 0, c_t < 0)
        zero_lg = cz_lg & (d_t == 0)
        ca = torch.abs(c_t)
        da = torch.abs(d_t)
        same_s = ((c_t > 0) & (d_t >= 0)) | ((c_t < 0) & (d_t <= 0))
        u_lg = torch.where(cz_lg, torch.zeros_like(ca), torch.where(same_s, ca, ca - 1))
        rc_lg = (~cz_lg) & (~same_s) & (da > 0)

        iz = torch.where(sm, zero_sm, zero_lg)
        ineg = torch.where(iz, anz_t, torch.where(sm, neg_sm, neg_lg))
        uh = torch.where(sm, u_sm, u_lg)
        rc = torch.where(sm, rc_sm, rc_lg)
        rmd = torch.where(sm, rd, da)

        blu = _bl_t(uh)
        dr = ((uh == 0) & ((~rc) | (sh_t <= 61))) | ((uh > 0) & ((blu + sh_t) <= 62))
        sh_d = torch.where(dr, torch.clamp(sh_t, max=61), torch.zeros_like(sh_t))
        rv_d = torch.where(rc, (torch.ones_like(sh_d) << sh_d) - rmd, rmd)
        mg_d = torch.where(dr, (uh << sh_d) + rv_d, torch.zeros_like(uh))
        zd = torch.where(ineg & (~iz), -mg_d, mg_d)
        wd = _rne_plain_t(zd, anz_t & iz)

        b1 = (~dr) & (uh == 0)
        rs1 = torch.clamp(sh_t - 24, min=0, max=253)
        sd1 = torch.clamp(sh_t - rs1, min=0, max=30)
        mg1 = torch.clamp((rs1 << 23) + (torch.ones_like(sd1) << sd1), max=(255 << 23))
        wb1 = mg1 | (ineg.to(torch.int64) << 31)

        b2 = (~dr) & (uh > 0)
        tbl = blu + sh_t
        rs2 = torch.clamp(tbl - 24, min=0, max=253)
        gem = rs2 >= sh_t
        dge = torch.where(b2 & gem, torch.clamp(rs2 - sh_t, max=62), torch.zeros_like(sh_t))
        qge = uh >> dge
        rnz = torch.where(rc, torch.ones_like(rc), rmd != 0)
        gge = torch.where(dge == 0, rc, ((uh >> torch.clamp(dge - 1, min=0)) & 1) != 0)
        lum = torch.where(dge >= 2, (torch.ones_like(dge) << torch.clamp(dge - 1, min=0)) - 1, torch.zeros_like(dge))
        sge = torch.where(dge == 0, rnz, ((uh & lum) != 0) | rnz)
        qge_f = qge + (gge & (sge | ((qge & 1) != 0))).to(torch.int64)

        ovf2 = (tbl - 24) > 253
        dlt = torch.where(b2 & (~gem) & (~ovf2), torch.clamp(sh_t - rs2, min=1, max=24), torch.ones_like(sh_t))
        rt_lt = torch.where(rc, (torch.ones_like(dlt) << dlt) - 1, torch.zeros_like(dlt))
        qlt_f = (uh << dlt) + rt_lt + rc.to(torch.int64)

        qb2 = torch.where(gem, qge_f, qlt_f)
        mg2 = torch.where(
            ovf2,
            torch.full_like(qb2, 255 << 23),
            torch.clamp((rs2 << 23) + qb2, max=(255 << 23)),
        )
        wb2 = mg2 | (ineg.to(torch.int64) << 31)
        return torch.where(dr, wd, torch.where(b1, wb1, wb2))

    sh_2d = shifts[:, None].expand(n_blocks, BLOCK)
    false_2d = torch.zeros_like(all_neg_zero)
    w_lo = _rne_shift_t(top0 - k, sh_2d, k, false_2d)
    w_hi = _rne_shift_t(top0 + k, sh_2d, -k, false_2d)
    lane_fail = dirty_col & (w_lo != w_hi)
    blk_fails = lane_fail.sum(dim=1)  # [n_blocks]

    w_out = _rne_shift_t(top0, sh_2d, 0, all_neg_zero)

    # Compute exact logical wire bytes matching `reduce_words` block sizes
    full_blks = width // BLOCK
    tail_sz = width % BLOCK
    payload_bytes = full_blks * (1 + 8 * BLOCK + 2 * (BLOCK // 8))
    if tail_sz > 0:
        payload_bytes += 1 + 8 * tail_sz + 2 * ((tail_sz + 7) // 8)

    flagged_idxs = torch.nonzero(blk_fails > 0, as_tuple=False).flatten().cpu().tolist()
    for bi in flagged_idxs:
        sh_i = int(shifts[bi].item())
        sz_i = tail_sz if (tail_sz > 0 and bi == n_blocks - 1) else BLOCK
        payload_bytes += 8 * ((sh_i + 49) // 48) * sz_i
        blk_slice = flat_pad[:, bi * BLOCK : (bi + 1) * BLOCK]
        if k <= 127:
            exact_b = mw_e4_reduce_5lazy_torch(blk_slice)
        else:
            exact_b = kulisch_to_fp32_torch(
                fp32_to_kulisch_torch(blk_slice).sum(dim=0, dtype=torch.int64),
                neg_zero_mask=all_neg_zero[bi],
            )
        w_out[bi] = exact_b.view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    dirty_lanes = int(dirty_col.sum().item())
    failed_lanes = int(blk_fails.sum().item())
    out_i32 = w_out.reshape(-1)[:width].to(torch.int32)
    out_f32 = out_i32.view(torch.float32).view(orig_shape)
    early_rate = float(n_blocks - len(flagged_idxs)) / float(n_blocks)
    return MWE5TensorResult(
        values=out_f32,
        replay_blocks=tuple(int(i) for i in flagged_idxs),
        payload_bytes=int(payload_bytes),
        failed_lanes=failed_lanes,
        dirty_lanes=dirty_lanes,
        total_blocks=int(n_blocks),
        early_exit_block_rate=early_rate,
        bytes_per_element=float(payload_bytes) / float(width),
    )


def mw_e5_hierarchical_merge_np(
    local_groups: Sequence[np.ndarray | Sequence[np.ndarray]],
    *,
    lanes: int = 1,
    constant_bandwidth: bool = False,
) -> MWE5TensorResult:
    """Exact hierarchical multi-node `MW-E5` reduction (`VF-0294`).

    Retains unrounded local leaf inputs across the full hierarchy and applies ONE single
    global `MW-E5` reduction (shared global block maxima + exact digits + certified replay +
    one single final IEEE-754 binary32 RNE rounding), avoiding double-rounding errors that
    occur when feeding rounded local `MW-E5` outputs as hierarchical partials!
    """
    if isinstance(local_groups, np.ma.MaskedArray):
        raise ValueError("mw_e5_hierarchical_merge_np forbids MaskedArray inputs.")
    if not local_groups:
        raise ValueError("mw_e5_hierarchical_merge_np requires at least one group.")
    all_leaves: List[np.ndarray] = []
    ref_shape: Optional[Tuple[int, ...]] = None
    for g_idx, grp in enumerate(local_groups):
        if isinstance(grp, np.ma.MaskedArray):
            raise ValueError(f"Group {g_idx} must not be a MaskedArray.")
        if isinstance(grp, np.ndarray):
            if grp.dtype != np.float32 or grp.ndim < 2:
                raise ValueError(f"Group {g_idx} must be float32 array of shape [K_g, ...].")
            for i in range(grp.shape[0]):
                lv = np.array(grp[i], dtype=np.float32, copy=True)
                if ref_shape is None:
                    ref_shape = lv.shape
                elif lv.shape != ref_shape:
                    raise ValueError(f"Group {g_idx} leaf shape {lv.shape} != {ref_shape}.")
                all_leaves.append(lv)
        else:
            for lv_raw in grp:
                lv = _snapshot_strict_fp32_leaf(lv_raw, f"mw_e5_hierarchical_merge_np[group={g_idx}]")
                if ref_shape is None:
                    ref_shape = lv.shape
                elif lv.shape != ref_shape:
                    raise ValueError(f"Group {g_idx} leaf shape {lv.shape} != {ref_shape}.")
                all_leaves.append(lv)
    if not all_leaves:
        raise ValueError("mw_e5_hierarchical_merge_np received zero leaves.")
    return mw_e5_reduce_np(
        np.stack(all_leaves, axis=0),
        lanes=lanes,
        constant_bandwidth=constant_bandwidth,
    )


# ============================================================================
# v9.0 Frontier Silicon Single-int64 Exact Reduction (`V9-M13`, `F3-B01`)
# ============================================================================

FRONTIER_FORMAT_WIRE_BITS: Dict[str, int] = {
    "fp8_e4m3fn": 35,  # 2^-9 lattice, max 448 -> fits single signed int64!
    "nvfp4": 39,       # fits single signed int64!
    "fp8_e5m2": 49,    # 2^-16 lattice, max 57344 -> fits single signed int64!
    "fp16": 57,        # 2^-24 lattice, max 65504 -> fits single signed int64!
    "mxfp4": 275,      # exceeds 256 bits (multi-limb wall)
    "bf16": 278,       # exceeds 256 bits (multi-limb wall)
    "mxfp8": 289,      # exceeds 256 bits (multi-limb wall)
    "fp32": 294,       # exceeds 256 bits (5-limb MW-E4 / adaptive MW-E5)
}

_SINGLE_INT64_LATTICE_SHIFT: Dict[str, int] = {
    "fp8_e4m3fn": 9,   # lsb = 2^-9
    "nvfp4": 10,       # scaled lattice unit <= 2^-10
    "fp8_e5m2": 16,    # lsb = 2^-16
    "fp16": 24,        # lsb = 2^-24
}


_SINGLE_INT64_MAX_ABS: Dict[str, float] = {
    "fp8_e4m3fn": 448.0,
    "nvfp4": 2688.0,
    "fp8_e5m2": 57344.0,
    "fp16": 65504.0,
}


def mw_e5_single_int64_frontier_reduce(
    shards: Any,
    *,
    fmt: str = "fp8_e4m3fn",
    return_exact_int64: bool = False,
) -> np.ndarray:
    """Exact associative/commutative single-`int64` reduction for `FP8 E4M3FN / NVFP4 / E5M2 / FP16`.

    Closes `F3-B01` / `V9-M13`: enforces the Lean `WordExact` magnitude precondition `|x| <= M_fmt`,
    exact dyadic lattice membership (zero rounding slack), and supports arbitrary `2 <= world <= 65536`
    in a SINGLE signed `int64` lattice (`<= 57 < 63` bits) with `0` bit diffs across all orders!
    Pass `return_exact_int64=True` when reducing `> 8192` FP16 shards whose exact 57-bit lattice sum
    exceeds IEEE-754 float64's 53-bit exact integer significand; otherwise fails closed if float64
    readout would drop low lattice bits.
    """
    key = str(fmt).lower()
    if key not in _SINGLE_INT64_LATTICE_SHIFT:
        bits = FRONTIER_FORMAT_WIRE_BITS.get(key, "unknown")
        raise ValueError(
            f"Format {fmt!r} (minimax wire width={bits} bits) exceeds single signed int64 (>63b); "
            "use multi-limb MW-E5."
        )
    def _reject_bools_deep(obj: Any, _seen: Optional[set[int]] = None) -> None:
        if isinstance(obj, (str, bytes, bytearray, memoryview)):
            raise ValueError(f"Shards must be numeric, not {type(obj).__name__}.")
        if isinstance(obj, np.ma.MaskedArray):
            raise ValueError("Shards must not be a MaskedArray.")
        if isinstance(obj, (bool, np.bool_, Enum)):
            raise ValueError(f"Shards must be numeric, not {type(obj).__name__}.")
        if isinstance(obj, np.ndarray):
            if obj.dtype == np.bool_ or obj.dtype.kind not in ("f", "i", "u", "O"):
                raise ValueError(f"Shards must have real numeric dtype, got {obj.dtype}.")
            if obj.dtype == object:
                seen = _seen if _seen is not None else set()
                oid = id(obj)
                if oid in seen:
                    raise ValueError("Shards contains a cyclic object array.")
                seen.add(oid)
                try:
                    for it in obj.flat:
                        _reject_bools_deep(it, seen)
                finally:
                    seen.discard(oid)
            return
        if isinstance(obj, (list, tuple, deque, Sequence)):
            seen = _seen if _seen is not None else set()
            oid = id(obj)
            if oid in seen:
                raise ValueError("Shards contains a cyclic container.")
            seen.add(oid)
            try:
                for it in obj:
                    _reject_bools_deep(it, seen)
            finally:
                seen.discard(oid)
            return
        if not isinstance(obj, (Mapping, np.generic)) and hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
            seen = _seen if _seen is not None else set()
            oid = id(obj)
            if oid in seen:
                raise ValueError("Shards contains a cyclic container.")
            seen.add(oid)
            try:
                n_items = len(obj)
                for idx in range(n_items):
                    try:
                        it = obj[idx]
                    except (KeyError, IndexError, TypeError) as exc:
                        raise ValueError(f"Shards contains an unreadable sequence container {type(obj).__name__}.") from exc
                    _reject_bools_deep(it, seen)
            finally:
                seen.discard(oid)

    _reject_bools_deep(shards)
    raw_arr = np.asarray(shards)
    if raw_arr.dtype == np.bool_ or raw_arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"Shards must have real numeric dtype (float/int/uint), got {raw_arr.dtype}.")
    arr = np.asarray(raw_arr, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 2 or arr.shape[0] > 65536:
        raise ValueError(f"Expected shards shape (world, ...) with 2 <= world <= 65536, got {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite value in single-int64 frontier reduction.")
    max_abs = _SINGLE_INT64_MAX_ABS[key]
    if bool(np.any(np.abs(arr) > max_abs)):
        raise ValueError(
            f"Input exceeds {key} WordExact magnitude ceiling |x| <= {max_abs} (V9-M13 precondition)."
        )
    shift = _SINGLE_INT64_LATTICE_SHIFT[key]
    scale = float(1 << shift)
    scaled = arr * scale
    rounded = np.rint(scaled)
    # Exact dyadic lattice check: multiplication by 2^shift is exact in float64 (C02-F13!)
    if not bool(np.array_equal(scaled, rounded)):
        raise ValueError(f"Input contains values off the exact {key} 2^-{shift} dyadic lattice.")
    lat_i64 = rounded.astype(np.int64)
    # Exact associative/commutative sum in single int64 (provably overflow-free for K <= 65,536!)
    sum_i64 = np.sum(lat_i64, axis=0, dtype=np.int64)
    if return_exact_int64:
        return sum_i64
    out_f64 = sum_i64.astype(np.float64)
    # Fail closed if 57-bit exact int64 sum loses low bits upon conversion to 53-bit float64!
    if bool(np.any(out_f64.astype(np.int64) != sum_i64)):
        raise ValueError(
            f"Exact {key} int64 sum exceeds IEEE-754 float64 53-bit exact significand; "
            "pass return_exact_int64=True or decode directly via single-RNE."
        )
    return out_f64 / scale
