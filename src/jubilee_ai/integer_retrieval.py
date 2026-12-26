# SPDX-License-Identifier: Apache-2.0
"""D04 ARGUS + D07 Exact-Integer Hybrid Retrieval Engine for Jubilee AI.

Provides bit-exact, pure-integer hybrid retrieval (dense Q36 cosine + exact Q24
BM25 + exact rational RRF fusion) backed by two-phase C* anti-resurrection
semantics (`Hot == Cold`, `DelSHA == 0` across all survivor insertion orders).

Key guarantees:
  - **Zero floating-point drift (`0` ULP):** IEEE-754 `binary32` input bytes are
    decoded exactly as integer rays, normalized via exact integer square-root
    round-to-nearest-even (`rne`) into split `Q15` high/low `int16` limbs (`Q30`
    wide, `Q36` canonical cosine scores).
  - **D07 Exact-Integer BLAS Containment (`q15_scan_dgemv_f64`, `q7_scan_sgemv_f32`):**
    Leverages IEEE-754 `binary64` DGEMV (`53`-bit exact integer significand) for
    `Q15` (`int16`) scans up to `d <= 8_389_120` (`32767^2 * 8_389_120 < 2^53`),
    achieving 0-ULP bit-identity to `int64` across arbitrary BLAS reduction trees
    and FMA schedules while caching contiguous `float64` views (or slab-streaming
    in `4096`-row blocks when `N > 16384` to bound peak RAM). Also provides
    `1024`-dim chunked CPU IEEE-754 `binary32` `Q7` (`int8`) SGEMV containment.
  - **Certified Interval-Bounded `gate36` Pruning:** When `gated=True`, runs the
    coarse `Q15` scan to construct mathematically guaranteed `[L_i, U_i]` bounds
    on every canonical `Q36` score, certifies fast-reject (`0` rows refined),
    exact `top1`/`top2` high-branch admit / low-branch reject, and order-statistic
    interval MAD-z admit/reject while refining only a tiny fraction of rows and
    remaining 100% bit-for-bit identical to brute-force full-`Q30` `gate36`.
  - **Zero `assert` statements (`python -O -B` safe)** and 100% pure-NumPy +
    Python stdlib runtime.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cmp_to_key
from hashlib import blake2b, sha256
from math import isqrt
from threading import RLock
from typing import Any
from unicodedata import unidata_version

import numpy as np

if __package__:
    from .audit_ledger import CStarTwoPhaseSemilattice
    from .hybrid_memory import (
        _normalize_exact_identity_text,
        canonical_content_hash,
        extract_structured_ids,
        tokenize_exact_bm25,
    )
else:
    from jubilee_ai.audit_ledger import CStarTwoPhaseSemilattice
    from jubilee_ai.hybrid_memory import (
        _normalize_exact_identity_text,
        canonical_content_hash,
        extract_structured_ids,
        tokenize_exact_bm25,
    )

B: int = 1 << 15
S: int = 1 << 30
Q: int = 1 << 36
SCORE_LIMIT: int = Q + 8192  # Exact max |round(dot / 2^24)| for Q30 rays bounded by 2^30 + 64
F: int = 1 << 24
MAX64: int = (1 << 63) - 1
MAX_D: int = 4096
MAX_N: int = 10_000_000
MAX_LEN: int = 1_000_000
MAX_TERMS: int = 4096

# D07 Exact-Integer BLAS Containment bounds (proven in lean/JubileeArgusD04.lean):
# - Q15 symmetric [-32767, 32767]: 8_389_120 * 32767^2 = 9_007_199_229_575_680 < 2^53.
# - Q15 full int16 [-32768, 32767]: 8_388_608 * 32768^2 = 2^23 * 2^30 = 2^53 (exact).
# - Q7 symmetric [-127, 127]: 1040 * 127^2 = 16_774_160 < 2^24.
# - Q7 full int8 [-128, 127] chunk: 1024 * 128^2 = 2^10 * 2^14 = 2^24 (exact).
MAX_Q15_DGEMV_D: int = 8_389_120
MAX_Q15_DGEMV_FULL_INT16_D: int = 8_388_608
MAX_Q7_SGEMV_CHUNK_D: int = 1040
Q7_SGEMV_CHUNK_D: int = 1024
DGEMV_CACHE_MAX_ROWS: int = 16_384
DGEMV_SLAB_ROWS: int = 4_096

__all__ = [
    "B",
    "S",
    "Q",
    "F",
    "MAX64",
    "MAX_D",
    "MAX_N",
    "MAX_LEN",
    "MAX_TERMS",
    "MAX_Q15_DGEMV_D",
    "MAX_Q15_DGEMV_FULL_INT16_D",
    "MAX_Q7_SGEMV_CHUNK_D",
    "Q7_SGEMV_CHUNK_D",
    "DGEMV_CACHE_MAX_ROWS",
    "DGEMV_SLAB_ROWS",
    "integer",
    "string",
    "rne",
    "Split",
    "encode",
    "idf24",
    "term24",
    "gate36",
    "q15_scan",
    "q15_scan_dgemv_f64",
    "q7_scan_sgemv_f32",
    "dense36",
    "fuse",
    "IntegerHybridMemory",
    "keyhash64",
    "TwoStageRouteDecision",
    "TwoStageKeyHashArgusRouter",
]


def integer(v: Any, low: int, high: int) -> int:
    """Validate that ``v`` is a strict ``int`` (not ``bool``) within ``[low, high]``."""
    if type(v) is not int or not low <= v <= high:
        raise ValueError("out-of-domain integer")
    return v


def string(v: Any) -> str:
    """Validate that ``v`` is a strict ``str`` encodable as valid UTF-8."""
    if type(v) is not str:
        raise ValueError("expected text")
    v.encode("utf-8", "strict")
    return v


def rne(n: int, d: int) -> int:
    """Exact round-to-nearest-even of the rational ``n / d`` for ``d > 0``."""
    if type(n) is not int or type(d) is not int or d <= 0:
        raise ValueError("invalid ratio")
    q, r = divmod(n, d)
    return q + int(r > d - r or (r == d - r and q % 2 == 1))


def _scaled(x: int, norm2: int, scale: int) -> int:
    """Nearest integer to ``x * scale / sqrt(norm2)`` with exact half-step RNE tie-break."""
    w = (x * scale) ** 2
    k = isqrt(w // norm2)
    mid = (2 * k + 1) ** 2 * norm2
    k += int(4 * w > mid or (4 * w == mid and k % 2 == 1))
    k = min(scale - 1, k)
    return -k if x < 0 else k


def _decode(word: int) -> int:
    """Decode an IEEE-754 binary32 bit pattern into an exact scaled integer significand."""
    e, m = (word >> 23) & 255, word & 8388607
    if e == 255:
        raise ValueError("nonfinite vector")
    a = ((m + 8388608) << (e - 1)) if e else m
    return -a if word >> 31 else a


def _ceil_norm(x: np.ndarray) -> int:
    """Exact integer ceiling of the Euclidean norm ``ceil(||x||_2)``."""
    return 1 + isqrt(int(np.matmul(x, x, dtype=np.int64)) - 1) if x.any() else 0


@dataclass(frozen=True)
class Split:
    """Canonical two-limb ``Q30 = B * hi + lo`` unit-vector split with ceiling norms."""

    hi: np.ndarray
    lo: np.ndarray
    nh: int
    nl: int

    def full(self) -> np.ndarray:
        """Reconstruct the exact ``Q30`` ``int64`` vector ``B * hi + lo``."""
        return self.hi.astype(np.int64) * B + self.lo


def encode(x: Any, dim: int) -> Split:
    """Encode a binary32 vector or integer ray into a canonical read-only ``Split``.

    ``bytes`` inputs are parsed as little-endian IEEE-754 ``binary32`` (`<f4`).
    ``np.ndarray`` inputs of ``float32`` (either endianness) are decoded directly
    from their bit patterns. Integer sequences/arrays denote exact rays, never
    raw Python floats.
    """
    integer(dim, 1, MAX_D)
    if type(x) is bytes:
        if len(x) != 4 * dim:
            raise ValueError("wrong byte count")
        a = [_decode(u) for u in np.frombuffer(x, dtype="<u4").tolist()]
    elif type(x) is np.ndarray and x.shape == (dim,) and x.dtype.kind == "f" and x.itemsize == 4:
        u = x.view(np.dtype("u4").newbyteorder(x.dtype.byteorder))
        a = [_decode(v) for v in u.tolist()]
    elif type(x) is np.ndarray and x.shape == (dim,) and x.dtype.kind in "ui":
        a = [integer(v, -MAX64 - 1, MAX64) for v in x.tolist()]
    elif type(x) in (tuple, list) and len(x) == dim:
        a = [integer(v, -MAX64 - 1, MAX64) for v in x]
    else:
        raise ValueError("expected a binary32 vector or integer ray")
    norm2 = sum(v * v for v in a)
    if not norm2:
        raise ValueError("zero vector")
    high = [_scaled(v, norm2, B) for v in a]
    wide = [_scaled(v, norm2, S) for v in a]
    residual = [v - B * h for v, h in zip(wide, high)]
    if max(map(abs, residual)) >= B or sum(v * v for v in wide) > (S + 64) ** 2:
        raise ArithmeticError("split bounds")
    h = np.asarray(high, dtype=np.int16)
    l = np.asarray(residual, dtype=np.int16)
    h.flags.writeable = l.flags.writeable = False
    return Split(h, l, _ceil_norm(h), _ceil_norm(l))


def _log_interval(p: int, q: int, bits: int) -> tuple[int, int]:
    """Certified directed fixed-point enclosure for ``2 * atanh(p / q)``, ``0 <= 3*p <= q``."""
    if not 0 <= 3 * p <= q or q <= 0:
        raise ValueError("log reduction")

    def down(x: int) -> int:
        a, r = divmod(x, q)
        return a * p + (r * p) // q

    def up(x: int) -> int:
        a, r = divmod(x, q)
        return a * p + (r * p + q - 1) // q

    lo = hi = 0
    pl, ph = down(1 << bits), up(1 << bits)
    for j in range(1, 2 * (bits // 3 + 3), 2):
        lo += (2 * pl) // j
        hi += (2 * ph + j - 1) // j
        pl, ph = down(down(pl)), up(up(ph))
    return lo, hi + 3 * ph


def idf24(n: int, df: int) -> int:
    """Exact ``Q24`` BM25 IDF ``RNE(2^24 * ln((2*n + 2) / (2*df + 1)))`` via integer intervals."""
    integer(n, 1, MAX_N)
    integer(df, 1, n)
    a, b = 2 * n + 2, 2 * df + 1
    k = 0
    while b * 2 <= a:
        b *= 2
        k += 1
    bits = 54
    while True:
        l, h = _log_interval(a - b, a + b, bits)
        u, v = _log_interval(1, 3, bits)
        d = 1 << (bits - 24)
        left, right = rne(k * u + l, d), rne(k * v + h, d)
        if left == right:
            return left
        bits *= 2  # rare ambiguous rounding boundary; refine with integer limbs only


def _muldiv(a: int, b: int, den: int) -> int:
    """Exact ``RNE(a * b / den)`` for nonnegative BM25 operands without 79-bit overflow."""
    if a == 0 or b <= MAX64 // a:
        return rne(a * b, den)
    q, r = 0, 0
    for j in range(a.bit_length() - 1, -1, -1):
        inc, r = divmod(2 * r + ((a >> j) & 1) * b, den)
        q = 2 * q + inc
    return q + int(r > den - r or (r == den - r and q % 2 == 1))


def term24(idf: int, f: int, length: int, total: int, n: int) -> int:
    """Exact ``Q24`` BM25 term contribution (``k1 = 3/2``, ``b = 3/4``, capped ``tf <= 3``)."""
    f = min(3, f)
    return _muldiv(idf, 20 * f * total, (8 * f + 3) * total + 9 * n * length)


def _median2(a: np.ndarray) -> int:
    """Exact doubled median ``a_sorted[(n-1)//2] + a_sorted[n//2]``."""
    i, j = (len(a) - 1) // 2, len(a) // 2
    p = np.partition(a, (i, j))
    return int(p[i]) + int(p[j])


def gate36(scores: np.ndarray | Sequence[int]) -> bool:
    """Canonical v10.1/v10.2 exact-integer margin + MAD-z OOD gate over ``Q36`` scores."""
    s = np.asarray(scores)
    if (
        s.ndim != 1
        or s.dtype != np.int64
        or len(s) == 0
        or int(s.max()) > Q + 16384
        or int(s.min()) < -Q - 16384
    ):
        raise ValueError("score domain")
    top = int(s.max())
    gap = top - int(np.partition(s, -2)[-2]) if len(s) > 1 else top
    high = 100 * top >= 56 * Q
    if high and 1000 * gap >= 5 * Q:
        return True
    if len(s) < 4 or 100 * top < 35 * Q or 1000 * gap < 8 * Q:
        return False
    m = _median2(s)
    d = _median2(np.abs(2 * s - m))
    return 2_000_000 * (2 * top - m) >= 3 * max(1_482_600 * d, 4 * Q)


def _q36(dots: np.ndarray) -> np.ndarray:
    """Exact vectorized RNE right-shift by 24 bits (`Q60 -> Q36`)."""
    a, r = np.divmod(dots, 1 << 24)
    return a + ((r > (1 << 23)) | ((r == (1 << 23)) & ((a & 1) == 1)))


def q15_scan(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Exact ``int64`` matrix-vector product over ``int16`` ``Q15`` limbs."""
    if not isinstance(matrix, np.ndarray) or not isinstance(query, np.ndarray):
        raise ValueError("expected numpy ndarrays")
    if matrix.dtype != np.int16 or query.dtype != np.int16:
        raise ValueError("expected int16 inputs")
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError("incompatible shapes")
    return np.matmul(matrix, query, dtype=np.int64)


def _q15_scan_dgemv_f64_precast(matrix_f64: np.ndarray, query_i16: np.ndarray) -> np.ndarray:
    """Internal fast path for cached contiguous ``float64`` view of ``Q15`` matrix."""
    q64 = query_i16.astype(np.float64)
    return np.rint(matrix_f64 @ q64).astype(np.int64)


def q15_scan_dgemv_f64(matrix_i16: np.ndarray, query_i16: np.ndarray) -> np.ndarray:
    """D07 Exact-Integer BLAS Containment for ``int16`` ``Q15`` scans (`0` ULP drift).

    For all ``d <= 8_389_120`` (always true for ``MAX_D = 4096``), every symmetric
    ``Q15`` product satisfies ``|a * b| <= 32767^2`` and every partial sum across
    arbitrary BLAS reduction trees or FMA chains satisfies
    ``sum |a_j * b_j| <= d * 32767^2 < 2^53`` (and for ``d <= 8_388_608``, even
    full two's-complement ``int16`` ``[-32768, 32767]`` satisfies
    ``sum |a_j * b_j| <= 2^53``). Because every integer in ``[-2^53, 2^53]`` is
    represented exactly in IEEE-754 ``binary64``, DGEMV followed by
    ``np.rint(...).astype(np.int64)`` is 0-ULP bit-identical to ``int64`` matmul.

    For matrices with ``N > 16384`` rows, streams ``4096``-row slabs to bound
    peak temporary RAM.
    """
    if not isinstance(matrix_i16, np.ndarray) or not isinstance(query_i16, np.ndarray):
        raise ValueError("expected numpy ndarrays")
    if matrix_i16.dtype != np.int16 or query_i16.dtype != np.int16:
        raise ValueError("expected int16 inputs")
    if matrix_i16.ndim != 2 or query_i16.ndim != 1 or matrix_i16.shape[1] != query_i16.shape[0]:
        raise ValueError("incompatible shapes")
    n, d = matrix_i16.shape
    if d > MAX_Q15_DGEMV_D:
        raise ValueError("dimension exceeds exact binary64 Q15 containment bound")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if d == 0:
        return np.zeros(n, dtype=np.int64)
    if d > MAX_Q15_DGEMV_FULL_INT16_D and (
        int(matrix_i16.min()) == -32768 or int(query_i16.min()) == -32768
    ):
        split = MAX_Q15_DGEMV_FULL_INT16_D
        return q15_scan_dgemv_f64(matrix_i16[:, :split], query_i16[:split]) + q15_scan_dgemv_f64(
            matrix_i16[:, split:], query_i16[split:]
        )
    q64 = query_i16.astype(np.float64)
    if n <= DGEMV_CACHE_MAX_ROWS:
        return np.rint(matrix_i16.astype(np.float64) @ q64).astype(np.int64)
    out = np.empty(n, dtype=np.int64)
    for start in range(0, n, DGEMV_SLAB_ROWS):
        end = start + DGEMV_SLAB_ROWS
        slab = matrix_i16[start:end].astype(np.float64)
        out[start:end] = np.rint(slab @ q64).astype(np.int64)
    return out


def q7_scan_sgemv_f32(
    matrix_i8: np.ndarray,
    query_i8: np.ndarray,
    *,
    allow_unsafe_tf32: bool = False,
) -> np.ndarray:
    """D07 Exact-Integer CPU ``binary32`` SGEMV Containment for ``int8`` ``Q7`` scans.

    Chunks ``d`` into ``1024``-dim slices and accumulates chunk outputs in ``int64``.
    Within each ``1024``-dim slice, symmetric ``[-127, 127]`` products satisfy
    ``1024 * 127^2 = 16_516_096 < 2^24`` (and full ``int8`` ``[-128, 127]`` satisfies
    ``1024 * 128^2 = 2^24``), so every partial sum lies in ``[-2^24, 2^24]`` and is
    represented with ``0``-ULP exactness in IEEE-754 ``binary32`` (24-bit significand).

    NVIDIA GPU TF32 Hazard Warning:
        On NVIDIA Ampere/Hopper/Blackwell GPUs, cuBLAS/PyTorch TF32 Tensor Core
        mode truncates ``float32`` inputs to a 10-bit mantissa (`11`-bit significand,
        exact only up to ``2^11 = 2048 < 127^2 = 16_129``), silently corrupting
        even a single ``Q7`` product! This function strictly requires CPU NumPy
        ``ndarray`` inputs (IEEE-754 ``binary32``, never GPU TF32); the
        ``allow_unsafe_tf32`` flag defaults to ``False`` to enforce explicit opt-in
        awareness at call sites that bridge accelerator backends.
    """
    if type(allow_unsafe_tf32) is not bool:
        raise ValueError("allow_unsafe_tf32 must be bool")
    if not isinstance(matrix_i8, np.ndarray) or not isinstance(query_i8, np.ndarray):
        raise ValueError("expected CPU numpy ndarrays")
    if matrix_i8.dtype != np.int8 or query_i8.dtype != np.int8:
        raise ValueError("expected int8 inputs")
    if matrix_i8.ndim != 2 or query_i8.ndim != 1 or matrix_i8.shape[1] != query_i8.shape[0]:
        raise ValueError("incompatible shapes")
    n, d = matrix_i8.shape
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if d == 0:
        return np.zeros(n, dtype=np.int64)
    out = np.zeros(n, dtype=np.int64)
    if n <= DGEMV_CACHE_MAX_ROWS:
        for col in range(0, d, Q7_SGEMV_CHUNK_D):
            col_end = col + Q7_SGEMV_CHUNK_D
            m32 = matrix_i8[:, col:col_end].astype(np.float32)
            q32 = query_i8[col:col_end].astype(np.float32)
            out += np.rint(m32 @ q32).astype(np.int64)
        return out
    for start in range(0, n, DGEMV_SLAB_ROWS):
        end = min(start + DGEMV_SLAB_ROWS, n)
        acc = np.zeros(end - start, dtype=np.int64)
        for col in range(0, d, Q7_SGEMV_CHUNK_D):
            col_end = col + Q7_SGEMV_CHUNK_D
            m32 = matrix_i8[start:end, col:col_end].astype(np.float32)
            q32 = query_i8[col:col_end].astype(np.float32)
            acc += np.rint(m32 @ q32).astype(np.int64)
        out[start:end] = acc
    return out


def _validate_scan_config(
    scan_mode: str,
    scan: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
) -> None:
    if scan is not None:
        if not callable(scan):
            raise ValueError("scan must be callable")
        return
    if type(scan_mode) is not str or scan_mode not in ("dgemv_f64", "int64"):
        raise ValueError("scan_mode must be 'dgemv_f64' or 'int64'")


def _run_coarse_scan(
    matrix: np.ndarray,
    query_hi: np.ndarray,
    n: int,
    scan: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    scan_mode: str,
    matrix_f64: np.ndarray | None,
) -> np.ndarray:
    if scan is not None:
        dots = scan(matrix, query_hi)
    elif scan_mode == "dgemv_f64":
        if matrix_f64 is not None:
            dots = _q15_scan_dgemv_f64_precast(matrix_f64, query_hi)
        else:
            dots = q15_scan_dgemv_f64(matrix, query_hi)
    else:
        dots = q15_scan(matrix, query_hi)
    if not isinstance(dots, np.ndarray) or dots.dtype != np.int64 or dots.shape != (n,):
        raise ArithmeticError("scan ABI")
    return dots


def _refine_indices(
    matrix: np.ndarray,
    rows: Sequence[Split],
    xq: np.ndarray,
    indices: np.ndarray,
    exact_scores: np.ndarray,
    refined_mask: np.ndarray,
) -> int:
    """Refine only unrefined row indices into ``exact_scores`` in 256-row blocks."""
    new_idx = indices[~refined_mask[indices]]
    count = len(new_idx)
    if count == 0:
        return 0
    for start in range(0, count, 256):
        sub = new_idx[start : start + 256]
        wide = matrix[sub].astype(np.int64) * B
        wide += np.stack([rows[int(i)].lo for i in sub])
        exact_scores[sub] = _q36(wide @ xq)
    refined_mask[new_idx] = True
    return count


def _select_topk(
    candidates: np.ndarray,
    cand_scores: np.ndarray,
    k: int,
    floor: int,
) -> list[tuple[int, int]]:
    if len(candidates) == 0:
        return []
    cut = int(np.partition(cand_scores, -k)[-k]) if len(cand_scores) > k else int(cand_scores.min())
    keep = np.flatnonzero((cand_scores >= cut) & (cand_scores >= floor))
    order = sorted(keep.tolist(), key=lambda i: (-int(cand_scores[i]), int(candidates[i])))
    return [(int(candidates[i]), int(cand_scores[i])) for i in order[:k]]


def dense36(
    matrix: np.ndarray,
    nh: np.ndarray,
    nl: np.ndarray,
    rows: Sequence[Split],
    query: Split,
    k: int,
    gated: bool,
    floor: int,
    scan: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    *,
    scan_mode: str = "dgemv_f64",
    matrix_f64: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """Exact-integer ``Q36`` top-``k`` dense retrieval with certified interval pruning.

    Rows must be passed in canonical SID order. Returns ``(ranked_hits, num_refined)``
    where ``ranked_hits`` is a list of ``(row_index, q36_score)`` pairs bit-for-bit
    identical to brute-force full-``Q30`` evaluation (including when ``gated=True``).
    """
    k = integer(k, 1, MAX_N)
    if type(gated) is not bool:
        raise ValueError("gated must be bool")
    _validate_scan_config(scan_mode, scan)
    n = len(rows)
    if n == 0:
        if gated:
            gate36(np.empty(0, dtype=np.int64))
        return [], 0

    xq = query.full()
    exact_scores = np.empty(n, dtype=np.int64)
    refined_mask = np.zeros(n, dtype=np.bool_)
    refined_count = 0

    # Fast direct full-refinement path only when ungated, k >= n, and floor cannot prune.
    if not gated and k >= n and floor <= -SCORE_LIMIT:
        all_idx = np.arange(n, dtype=np.intp)
        refined_count = _refine_indices(matrix, rows, xq, all_idx, exact_scores, refined_mask)
        return _select_topk(all_idx, exact_scores, k, floor), refined_count

    dots = _run_coarse_scan(matrix, query.hi, n, scan, scan_mode, matrix_f64)
    center = dots * S
    radius = nh * (B * query.nl) + nl * _ceil_norm(xq)
    lower = _q36(center - radius)
    upper = _q36(center + radius)

    if not gated:
        if k < n:
            kth = int(np.partition(lower, -k)[-k])
            threshold = kth if kth >= floor else floor
        else:
            threshold = floor
        candidates = np.flatnonzero(upper >= threshold)
        if len(candidates) == 0:
            return [], 0
        refined_count = _refine_indices(matrix, rows, xq, candidates, exact_scores, refined_mask)
        return _select_topk(candidates, exact_scores[candidates], k, floor), refined_count

    # --- Certified Interval-Bounded gate36 (gated=True) ---
    # Guard against synthetic out-of-domain Splits: fall back to full refinement + gate36.
    if int(upper.max()) > 2 * Q or int(lower.min()) < -2 * Q:
        all_idx = np.arange(n, dtype=np.intp)
        refined_count = _refine_indices(matrix, rows, xq, all_idx, exact_scores, refined_mask)
        if not gate36(exact_scores):
            return [], refined_count
        return _select_topk(all_idx, exact_scores, k, floor), refined_count

    # Step 1: Fast definite-reject (0 rows refined).
    if int(upper.max()) * 100 < 35 * Q:
        return [], 0

    all_refined = False

    if n == 1:
        idx0 = np.array([0], dtype=np.intp)
        refined_count += _refine_indices(matrix, rows, xq, idx0, exact_scores, refined_mask)
        if not gate36(exact_scores):
            return [], refined_count
        all_refined = True
    else:
        # Step 2: Refine only the small set {i : U_i >= second_largest(L)} for exact top1/top2.
        second_l = int(np.partition(lower, -2)[-2])
        top2_cands = np.flatnonzero(upper >= second_l)
        refined_count += _refine_indices(matrix, rows, xq, top2_cands, exact_scores, refined_mask)
        top_vals = exact_scores[top2_cands]
        if int(top_vals.max()) > Q + 16384 or int(top_vals.min()) < -Q - 16384:
            raise ValueError("score domain")
        # Tighten [L, U] to exact values on already-refined rows.
        lower[top2_cands] = top_vals
        upper[top2_cands] = top_vals

        part2 = np.partition(top_vals, -2)
        top1 = int(part2[-1])
        top2 = int(part2[-2])
        gap = top1 - top2

        # Step 3: Exact fast-admit (high branch).
        if 100 * top1 >= 56 * Q and 1000 * gap >= 5 * Q:
            all_refined = refined_count == n
        # Step 4: Exact fast-reject (low branch).
        elif n < 4 or 100 * top1 < 35 * Q or 1000 * gap < 8 * Q:
            return [], refined_count
        # Step 5: Exact interval MAD-z certification (medium branch, n >= 4).
        elif refined_count == n:
            if not gate36(exact_scores):
                return [], refined_count
            all_refined = True
        else:
            m_lo = _median2(lower)
            m_hi = _median2(upper)
            two = np.int64(2)
            lo_diff = two * lower - np.int64(m_hi)
            hi_diff = two * upper - np.int64(m_lo)
            d_lo = np.maximum(np.int64(0), np.maximum(lo_diff, -hi_diff))
            d_hi = np.maximum(np.abs(lo_diff), np.abs(hi_diff))
            mad_lo = _median2(d_lo)
            mad_hi = _median2(d_hi)

            if 2_000_000 * (2 * top1 - m_hi) >= 3 * max(1_482_600 * mad_hi, 4 * Q):
                # Certified admit: proceed to top-k interval pruning.
                all_refined = False
            elif 2_000_000 * (2 * top1 - m_lo) < 3 * max(1_482_600 * mad_lo, 4 * Q):
                # Certified reject: return immediately without refining remaining rows.
                return [], refined_count
            else:
                # Razor-thin interval straddles z = 3.0: refine remaining rows for exact gate36.
                remaining = np.flatnonzero(~refined_mask)
                refined_count += _refine_indices(
                    matrix, rows, xq, remaining, exact_scores, refined_mask
                )
                if not gate36(exact_scores):
                    return [], refined_count
                all_refined = True

    # Step 6: Top-k selection (re-using already-refined rows without re-computing them).
    if all_refined:
        all_idx = np.arange(n, dtype=np.intp)
        return _select_topk(all_idx, exact_scores, k, floor), refined_count

    if k < n:
        kth = int(np.partition(lower, -k)[-k])
        threshold = kth if kth >= floor else floor
    else:
        threshold = floor
    candidates = np.flatnonzero(upper >= threshold)
    if len(candidates) == 0:
        return [], refined_count
    refined_count += _refine_indices(matrix, rows, xq, candidates, exact_scores, refined_mask)
    return _select_topk(candidates, exact_scores[candidates], k, floor), refined_count


def fuse(
    lexical: Sequence[str],
    dense: Sequence[str],
    offset: int = 60,
) -> list[tuple[str, tuple[int, int], str]]:
    """Exact rational Reciprocal Rank Fusion (one vote per SID per view).

    Returns ``[(sid, (numerator, denominator), source_tag), ...]`` sorted by
    exact cross-multiplied descending RRF score, tie-broken lexicographically by SID.
    """
    integer(offset, 0, 65535)
    scores: dict[str, tuple[int, int, int]] = {}
    for flag, hits in ((1, lexical), (2, dense)):
        if len(hits) > 65535:
            raise ValueError("rank cap")
        for rank, sid in enumerate(hits, 1):
            a, b, f = scores.get(sid, (0, 1, 0))
            if f & flag:
                raise ValueError("duplicate vote")
            t = offset + rank
            scores[sid] = (a * t + b, b * t, f | flag)

    def compare(i: str, j: str) -> int:
        a, b, _ = scores[i]
        c, d, _ = scores[j]
        return c * b - a * d if a * d != c * b else (i > j) - (i < j)

    names = ("", "bm25", "dense", "dual_rrf")
    return [
        (sid, scores[sid][:2], names[scores[sid][2]])
        for sid in sorted(scores, key=cmp_to_key(compare))
    ]


@dataclass(frozen=True)
class _Row:
    role: str
    text: str
    answer: str
    length: int
    counts: Counter[str]
    vec: Split | None
    content_hash: str


class IntegerHybridMemory:
    """Thread-safe exact-integer hybrid memory synchronized with a ``C*`` ledger.

    Maintains ``Hot == Cold`` (`DelSHA == 0`) across arbitrary deletion masks and
    ``k!`` survivor insertion orders, with zero ledger tombstone data leaked into
    ``canonical_digest()``.
    """

    def __init__(
        self,
        dim_e: int,
        *,
        cstar: CStarTwoPhaseSemilattice | None = None,
        dense_floor_q36: int = Q // 2,
        bm25_floor_q24: int = 0,
        scan_mode: str = "dgemv_f64",
        scan: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.dim = integer(dim_e, 1, MAX_D)
        self._floor = integer(dense_floor_q36, -SCORE_LIMIT, SCORE_LIMIT + 1)
        self._bm = integer(bm25_floor_q24, 0, MAX64)
        _validate_scan_config(scan_mode, scan)
        self._scan_mode = scan_mode
        self._scan = scan
        self.cstar = CStarTwoPhaseSemilattice() if cstar is None else cstar
        self._lock = RLock()
        self._rows: dict[str, _Row] = {}
        self._post: dict[str, dict[str, int]] = {}
        self._content_post: dict[str, set[str]] = {}
        self._tombstoned_content_hashes: set[str] = set()
        self._active_norm_ids: dict[str, str] = {}
        self._tombstoned_norm_ids: set[str] = set()
        self._active_norm_roles: dict[str, str] = {}
        self._tombstoned_norm_roles: set[str] = set()
        self._synced_cstar_dead: set[str] = set()
        self._synced_cstar_dead_roles: set[str] = set()
        self._idf: dict[int, int] = {}
        self._total = 0
        self._revision = -1
        self._cache: (
            tuple[
                list[str],
                np.ndarray,
                np.ndarray | None,
                np.ndarray,
                np.ndarray,
                list[Split],
            ]
            | None
        ) = None

    @staticmethod
    def _norm_key(text: str) -> str:
        return " ".join(_normalize_exact_identity_text(string(text)).strip().split()).casefold()

    @property
    def scan_mode(self) -> str:
        """Configured default coarse scan mode (`'dgemv_f64'` or `'int64'`)."""
        return self._scan_mode

    def __len__(self) -> int:
        with self._lock, self.cstar._lock:
            self._sync()
            return len(self._rows)

    def _invalidate(self) -> None:
        self._cache = None
        self._idf = {}

    def _drop(self, sid: str, *, tombstone_sid: bool = True, tombstone_role: bool = True) -> bool:
        row = self._rows.pop(sid, None)
        nsid = self._norm_key(sid)
        if tombstone_sid:
            self._tombstoned_norm_ids.add(nsid)
        if self._active_norm_ids.get(nsid) == sid:
            self._active_norm_ids.pop(nsid, None)
        if row is None:
            return False
        nrk = self._norm_key(row.role)
        if tombstone_role:
            self._tombstoned_norm_roles.add(nrk)
        if self._active_norm_roles.get(nrk) == row.role:
            self._active_norm_roles.pop(nrk, None)
        self._total -= row.length
        for t in row.counts:
            bucket = self._post[t]
            del bucket[sid]
            if not bucket:
                del self._post[t]
        cb = self._content_post.get(row.content_hash)
        if cb is not None:
            cb.discard(sid)
            if not cb:
                del self._content_post[row.content_hash]
        self._invalidate()
        return True

    def _sync(self) -> None:
        if self._revision != self.cstar.revision:
            with self.cstar._lock:
                rev, live, roles = self.cstar.snapshot_live_roles()
                dead_all = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                tomb_roles = set(self.cstar.tombstoned_roles)
                for rk, claims in self.cstar.role_claims.items():
                    if claims and min(claims) in dead_all:
                        tomb_roles.add(rk)
            for tsid in dead_all - self._synced_cstar_dead:
                self._tombstoned_norm_ids.add(self._norm_key(tsid))
                self._synced_cstar_dead.add(tsid)
            for trk in tomb_roles - self._synced_cstar_dead_roles:
                self._tombstoned_norm_roles.add(self._norm_key(trk))
                self._synced_cstar_dead_roles.add(trk)
            for sid, row in list(self._rows.items()):
                if (
                    sid not in live
                    or roles.get(sid) != row.role
                    or row.role in tomb_roles
                ):
                    self._drop(
                        sid,
                        tombstone_sid=(sid in dead_all),
                        tombstone_role=(row.role in tomb_roles),
                    )
            self._revision = rev

    def enroll_fact(
        self,
        item_id: str,
        text: str,
        *,
        embedding: Any = None,
        answer: str | None = None,
        role_key: str | None = None,
        content_key: str | None = None,
    ) -> bool:
        """Enroll a fact under sticky ``C*`` governance; returns ``False`` if refused."""
        sid = string(item_id)
        role = "skill_role:" + sid if role_key is None else string(role_key)
        if not sid or not role:
            raise ValueError("empty ID or role")
        nsid = self._norm_key(sid)
        nrk = self._norm_key(role)
        toks = tokenize_exact_bm25(string(text))
        integer(len(toks), 0, MAX_LEN)
        ch = canonical_content_hash(text if content_key is None else string(content_key))
        row = _Row(
            role,
            text,
            text if answer is None else string(answer),
            len(toks),
            Counter(toks),
            None if embedding is None else encode(embedding, self.dim),
            ch,
        )
        with self._lock, self.cstar._lock:
            self._sync()
            if (
                sid in self._rows
                or nsid in self._active_norm_ids
                or nsid in self._tombstoned_norm_ids
                or nrk in self._active_norm_roles
                or nrk in self._tombstoned_norm_roles
                or ch in self._tombstoned_content_hashes
            ):
                return False
            integer(len(self._rows) + 1, 1, MAX_N)
            ok, _ = self.cstar.enroll(sid, role_key=role)
            if not ok:
                return False
            try:
                for t, f in row.counts.items():
                    self._post.setdefault(t, {})[sid] = f
                self._content_post.setdefault(ch, set()).add(sid)
                self._rows[sid] = row
                self._active_norm_ids[nsid] = sid
                self._active_norm_roles[nrk] = role
                self._total += row.length
                self._invalidate()
                self._revision = self.cstar.revision
            except Exception:
                self.cstar.excise(sid)
                self._rows.pop(sid, None)
                if self._active_norm_ids.get(nsid) == sid:
                    self._active_norm_ids.pop(nsid, None)
                if self._active_norm_roles.get(nrk) == role:
                    self._active_norm_roles.pop(nrk, None)
                cb = self._content_post.get(ch)
                if cb is not None:
                    cb.discard(sid)
                    if not cb:
                        del self._content_post[ch]
                for t in row.counts:
                    if t in self._post:
                        self._post[t].pop(sid, None)
                        if not self._post[t]:
                            del self._post[t]
                self._total = sum(r.length for r in self._rows.values())
                self._invalidate()
                self._revision = -1
                raise
            return True

    def hot_excise(self, item_id: str) -> bool:
        """Irrevocably tombstone ``item_id`` (and its role) in ``C*`` and excise all state."""
        sid = string(item_id)
        with self._lock, self.cstar._lock:
            self._sync()
            prev_role = self.cstar.skill_roles.get(sid)
            self.cstar.excise(sid)
            self._tombstoned_norm_ids.add(self._norm_key(sid))
            self._synced_cstar_dead.add(sid)
            if prev_role is not None:
                self._tombstoned_norm_roles.add(self._norm_key(prev_role))
                self._synced_cstar_dead_roles.add(prev_role)
            erased = self._drop(sid)
            self._revision = self.cstar.revision
            return erased

    def excise_by_content_hash(
        self,
        content_hash_or_text: str,
        *,
        is_hex_digest: bool = False,
    ) -> list[str]:
        """Atomically excise ALL surviving facts matching a canonical content hash across tasks/tenants.

        Preserves ``Hot == Cold`` (``DelSHA == 0``) and Sticky ``C*`` anti-resurrection on every copy.
        """
        if type(is_hex_digest) is not bool:
            raise ValueError("is_hex_digest must be bool")
        if is_hex_digest:
            ch = string(content_hash_or_text).lower()
            if len(ch) != 64 or any(c not in "0123456789abcdef" for c in ch):
                raise ValueError("expected 64-char hex sha256 digest")
        else:
            ch = canonical_content_hash(string(content_hash_or_text))
        with self._lock, self.cstar._lock:
            self._sync()
            self._tombstoned_content_hashes.add(ch)
            targets = sorted(self._content_post.get(ch, ()))
            excised: list[str] = []
            for sid in targets:
                self.cstar.excise(sid)
                if self._drop(sid):
                    excised.append(sid)
            self._revision = self.cstar.revision
            return excised

    def _dense_cache(
        self,
    ) -> (
        tuple[
            list[str],
            np.ndarray,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            list[Split],
        ]
        | None
    ):
        if self._cache is None:
            ids = sorted(i for i, r in self._rows.items() if r.vec is not None)
            rows: list[Split] = []
            for i in ids:
                vec = self._rows[i].vec
                if vec is not None:
                    rows.append(vec)
            if not rows:
                return None
            matrix = np.stack([v.hi for v in rows])
            matrix.flags.writeable = False
            mat_f64: np.ndarray | None = None
            if (
                self._scan is None
                and self._scan_mode == "dgemv_f64"
                and len(rows) <= DGEMV_CACHE_MAX_ROWS
            ):
                mat_f64 = np.ascontiguousarray(matrix, dtype=np.float64)
                mat_f64.flags.writeable = False
            self._cache = (
                ids,
                matrix,
                mat_f64,
                np.array([v.nh for v in rows], dtype=np.int64),
                np.array([v.nl for v in rows], dtype=np.int64),
                rows,
            )
        return self._cache

    def rank_views(
        self,
        query: str,
        *,
        query_embedding: Any = None,
        candidate_k: int = 10,
        use_margin_ood_gate: bool = True,
        require_structured_id_hit: bool = True,
        scan_mode: str | None = None,
        scan: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> tuple[list[tuple[str, int]], list[tuple[str, int]], int]:
        """Rank lexical ``Q24`` BM25 and dense ``Q36`` views independently.

        Returns ``(lexical_hits, dense_hits, num_dense_rows_refined)``.
        """
        k = integer(candidate_k, 1, 65535)
        if type(use_margin_ood_gate) is not bool or type(require_structured_id_hit) is not bool:
            raise ValueError("flags must be bool")
        eff_scan_mode = self._scan_mode if scan_mode is None else scan_mode
        eff_scan = self._scan if scan is None else scan
        _validate_scan_config(eff_scan_mode, eff_scan)
        terms = sorted(set(tokenize_exact_bm25(string(query))))
        integer(len(terms), 0, MAX_TERMS)
        vec = None if query_embedding is None else encode(query_embedding, self.dim)
        with self._lock, self.cstar._lock:
            self._sync()
            if require_structured_id_hit:
                codes = extract_structured_ids(query)
                if codes and not any(t in self._post for t in codes):
                    return [], [], 0
            n, total = len(self._rows), self._total
            scores: dict[str, int] = {}
            for tok in terms:
                bucket = self._post.get(tok)
                if not bucket:
                    continue
                df = len(bucket)
                if df not in self._idf:
                    self._idf[df] = idf24(n, df)
                w = self._idf[df]
                for i, f in bucket.items():
                    scores[i] = scores.get(i, 0) + term24(w, f, self._rows[i].length, total, n)
            lex = sorted(
                ((i, v) for i, v in scores.items() if v > self._bm),
                key=lambda z: (-z[1], z[0]),
            )[:k]
            cache = self._dense_cache() if vec is not None else None
            if cache is None:
                return lex, [], 0
            ids, mat, mat_f64, nh, nl, rows = cache
            floor = (35 * Q + 99) // 100 if use_margin_ood_gate else self._floor
            use_f64_cache = mat_f64 if (eff_scan is None and eff_scan_mode == "dgemv_f64") else None
            dense, count = dense36(
                mat,
                nh,
                nl,
                rows,
                vec,
                k,
                use_margin_ood_gate,
                floor,
                scan=eff_scan,
                scan_mode=eff_scan_mode,
                matrix_f64=use_f64_cache,
            )
            return lex, [(ids[j], v) for j, v in dense], count

    def retrieve_dual_rrf(
        self,
        query: str,
        *,
        query_embedding: Any = None,
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: int = 60,
        use_margin_ood_gate: bool = True,
        require_structured_id_hit: bool = True,
    ) -> list[tuple[str, tuple[int, int], str, str]]:
        """Retrieve top-``k`` facts via exact rational dual-view RRF fusion."""
        k = integer(top_k, 0, 65535)
        if not k:
            return []
        with self._lock, self.cstar._lock:
            a, b, _ = self.rank_views(
                query,
                query_embedding=query_embedding,
                candidate_k=max(k, integer(candidate_k, 1, 65535)),
                use_margin_ood_gate=use_margin_ood_gate,
                require_structured_id_hit=require_structured_id_hit,
            )
            ranked = fuse([i for i, _ in a], [i for i, _ in b], rrf_k)
            return [(i, score, self._rows[i].answer, src) for i, score, src in ranked[:k]]

    def canonical_digest(self) -> str:
        """Compute canonical serving-plane SHA-256 digest (`DelSHA == 0`, zero ledger leakage)."""
        with self._lock, self.cstar._lock:
            self._sync()
            h = sha256(b"JUBILEE-D04-v1\x00")

            def put(b: bytes) -> None:
                h.update(len(b).to_bytes(8, "little"))
                h.update(b)

            for x in (self.dim, self._floor, self._bm, unidata_version, len(self._rows)):
                put(str(x).encode("ascii"))
            for sid in sorted(self._rows):
                r = self._rows[sid]
                for x in (sid, r.role, r.text, r.answer):
                    put(x.encode("utf-8"))
                for a in (r.vec.hi, r.vec.lo) if r.vec else (None, None):
                    put(b"" if a is None else a.astype("<i2", copy=False).tobytes())
            return h.hexdigest()


# ============================================================================
# Two-Stage Own-Route Router: KeyHash64 (Zero-Answer Exact) -> ARGUS Q36 Centroid
# ============================================================================

_KEYHASH64_DEFAULT_KEY: bytes = b"JUBILEE_KEYSIG_V1"


def keyhash64(query: str, *, key: bytes = _KEYHASH64_DEFAULT_KEY) -> int:
    """Compute a deterministic 64-bit keyed BLAKE2b signature over a case-folded NFD-normalized query string.

    Stores ZERO answer bits and ZERO raw query text (`8 bytes/key`), closing the Wall-F1
    routing gap on unclusterable random-key tasks (e.g., `ComposeCL Symbol-QA`) while keeping
    mathematical superscripts/subscripts distinct (`10² != 102`) and preserving exact `Hot == Cold`.
    """
    if type(key) is not bytes or not (1 <= len(key) <= 64):
        raise ValueError("key must be 1..64 bytes")
    norm = " ".join(_normalize_exact_identity_text(string(query)).strip().split()).casefold()
    digest = blake2b(norm.encode("utf-8"), digest_size=8, key=key).digest()
    return int.from_bytes(digest, "little", signed=False)


@dataclass(frozen=True)
class TwoStageRouteDecision:
    """Exact integer routing outcome returned by ``TwoStageKeyHashArgusRouter.route``."""

    skill_id: str | None
    stage: str
    score_q36: int | None
    margin_q36: int | None


@dataclass(frozen=True)
class _SkillEntry:
    role: str
    centroid: Split
    key_hashes: frozenset[int]


class TwoStageKeyHashArgusRouter:
    """Zero-answer, 0-ULP Two-Stage Own-Route Router (`KeyHash64 -> ARGUS Q36 + OOD Gate`).

    - **Stage 1 (`keyhash64`):** `O(1)` lookup on 64-bit keyed BLAKE2b query signatures
      (`8 B/key`, zero raw text or answer bits stored). If two surviving skills collide on the
      same key hash, Stage 1 cleanly falls through to Stage 2; excising either skill restores
      unique Stage-1 matching automatically (`Hot == Cold`, `k!` permutation-invariant).
    - **Stage 2 (`argus_centroid`):** Exact 0-ULP `ARGUS` two-limb `Q30/Q36` cosine similarity
      against surviving skill centroids with deterministic `(-score, skill_id)` tie-break and
      calibrated integer `Q36` OOD floor + margin gate (abstains cleanly to frozen base with
      `0.0` general-capability drift!).
    - Governed by a sticky `CStarTwoPhaseSemilattice` (`Hot == Cold`, `DelSHA == 0`).
    """

    def __init__(
        self,
        dim_e: int,
        *,
        cstar: CStarTwoPhaseSemilattice | None = None,
        ood_floor_q36: int = 0,
        min_margin_q36: int = 0,
        hash_key: bytes = _KEYHASH64_DEFAULT_KEY,
        scan_mode: str = "dgemv_f64",
        tombstone_excised_centroids: bool = True,
        centroid_tombstone_cos_q36: int = (999 * Q) // 1000,
    ) -> None:
        self.dim = integer(dim_e, 1, MAX_D)
        self._base_ood_floor_q36 = integer(ood_floor_q36, -SCORE_LIMIT, SCORE_LIMIT + 1)
        self._ood_floor_q36 = self._base_ood_floor_q36
        self._min_margin_q36 = integer(min_margin_q36, 0, 2 * SCORE_LIMIT)
        self._calibrated_ood_vecs: tuple[Split, ...] | None = None
        self._calibrated_ood_bps: int | None = None
        self._calibration_dirty: bool = False
        if type(tombstone_excised_centroids) is not bool:
            raise ValueError("tombstone_excised_centroids must be bool")
        self._tombstone_excised_centroids = tombstone_excised_centroids
        self._centroid_tombstone_cos_q36 = integer(centroid_tombstone_cos_q36, -SCORE_LIMIT, SCORE_LIMIT + 1)
        if type(hash_key) is not bytes or not (1 <= len(hash_key) <= 64):
            raise ValueError("hash_key must be 1..64 bytes")
        self._hash_key = hash_key
        _validate_scan_config(scan_mode, None)
        self._scan_mode = scan_mode
        self.cstar = CStarTwoPhaseSemilattice() if cstar is None else cstar
        self._lock = RLock()
        self._skills: dict[str, _SkillEntry] = {}
        self._active_norm_sids: dict[int, str] = {}
        self._active_norm_roles: dict[int, str] = {}
        self._hash_to_sids: dict[int, set[str]] = {}
        self._tombstoned_key_hashes: set[int] = set()
        self._excised_key_hashes: set[int] = set()
        self._tombstoned_norm_sids: set[int] = set()
        self._tombstoned_norm_roles: set[int] = set()
        self._tombstoned_centroids: list[Split] = []
        self._synced_cstar_dead: set[str] = set()
        self._synced_cstar_dead_roles: set[str] = set()
        self._revision = -1
        self._cache: (
            tuple[
                list[str],
                np.ndarray,
                np.ndarray | None,
                np.ndarray,
                np.ndarray,
                list[Split],
            ]
            | None
        ) = None

    def __len__(self) -> int:
        with self._lock, self.cstar._lock:
            self._sync()
            return len(self._skills)

    def _sid_norm_hash(self, sid: str) -> int:
        norm = " ".join(_normalize_exact_identity_text(string(sid)).strip().split()).casefold()
        digest = blake2b(norm.encode("utf-8"), digest_size=8, key=self._hash_key).digest()
        return int.from_bytes(digest, "little", signed=False)

    def _drop(
        self,
        sid: str,
        *,
        tombstone_sid: bool = True,
        tombstone_role: bool = True,
        tombstone_features: bool = True,
    ) -> bool:
        ent = self._skills.pop(sid, None)
        sid_nh = self._sid_norm_hash(sid)
        if tombstone_sid:
            self._tombstoned_norm_sids.add(sid_nh)
        if self._active_norm_sids.get(sid_nh) == sid:
            self._active_norm_sids.pop(sid_nh, None)
        if ent is None:
            return False
        role_nh = self._sid_norm_hash(ent.role)
        if tombstone_role:
            self._tombstoned_norm_roles.add(role_nh)
        if self._active_norm_roles.get(role_nh) == ent.role:
            self._active_norm_roles.pop(role_nh, None)
        if tombstone_features and self._tombstone_excised_centroids:
            self._tombstoned_centroids.append(ent.centroid)
        for h64 in ent.key_hashes:
            if tombstone_features:
                self._excised_key_hashes.add(h64)
            bucket = self._hash_to_sids.get(h64)
            if bucket is not None:
                bucket.discard(sid)
                if not bucket:
                    del self._hash_to_sids[h64]
                    if tombstone_features:
                        self._tombstoned_key_hashes.add(h64)
        self._cache = None
        if self._calibrated_ood_vecs is not None:
            self._calibration_dirty = True
        return True

    def _compute_ood_floor_locked(self, vecs: tuple[Split, ...], bps: int) -> int:
        cache = self._centroid_cache()
        if cache is None:
            return self._base_ood_floor_q36
        _ids, mat, mat_f64, nh, nl, rows = cache
        max_scores: list[int] = []
        for vec in vecs:
            top, _ = dense36(
                mat,
                nh,
                nl,
                rows,
                vec,
                1,
                False,
                -SCORE_LIMIT,
                scan_mode=self._scan_mode,
                matrix_f64=mat_f64,
            )
            max_scores.append(top[0][1] if top else -SCORE_LIMIT)
        max_scores.sort()
        idx = (bps * (len(max_scores) - 1)) // 10000
        return min(SCORE_LIMIT + 1, max_scores[idx] + 1)

    def _refresh_learned_floor_locked(self) -> None:
        if self._calibration_dirty and self._calibrated_ood_vecs is not None and self._calibrated_ood_bps is not None:
            self._ood_floor_q36 = self._compute_ood_floor_locked(
                self._calibrated_ood_vecs, self._calibrated_ood_bps
            )
            self._calibration_dirty = False

    def _sync(self) -> None:
        if self._revision != self.cstar.revision:
            with self.cstar._lock:
                rev, live, roles = self.cstar.snapshot_live_roles()
                dead_all = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                tomb_roles = set(self.cstar.tombstoned_roles)
                for rk, claims in self.cstar.role_claims.items():
                    if claims and min(claims) in dead_all:
                        tomb_roles.add(rk)
            for tsid in dead_all - self._synced_cstar_dead:
                self._tombstoned_norm_sids.add(self._sid_norm_hash(tsid))
                self._synced_cstar_dead.add(tsid)
            for trk in tomb_roles - self._synced_cstar_dead_roles:
                self._tombstoned_norm_roles.add(self._sid_norm_hash(trk))
                self._synced_cstar_dead_roles.add(trk)
            for sid, ent in list(self._skills.items()):
                if (
                    sid not in live
                    or roles.get(sid) != ent.role
                    or ent.role in tomb_roles
                ):
                    is_dead = sid in dead_all
                    role_dead = ent.role in tomb_roles
                    self._drop(
                        sid,
                        tombstone_sid=is_dead,
                        tombstone_role=role_dead,
                        tombstone_features=(is_dead or role_dead),
                    )
            self._revision = rev

    def _centroid_cache(
        self,
    ) -> (
        tuple[
            list[str],
            np.ndarray,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            list[Split],
        ]
        | None
    ):
        if self._cache is None:
            ids = sorted(self._skills.keys())
            if not ids:
                return None
            rows = [self._skills[i].centroid for i in ids]
            mat = np.ascontiguousarray(np.stack([r.hi for r in rows]), dtype=np.int16)
            mat_f64 = (
                np.ascontiguousarray(mat, dtype=np.float64)
                if self._scan_mode == "dgemv_f64" and len(ids) <= DGEMV_CACHE_MAX_ROWS
                else None
            )
            nh = np.asarray([r.nh for r in rows], dtype=np.int64)
            nl = np.asarray([r.nl for r in rows], dtype=np.int64)
            self._cache = (ids, mat, mat_f64, nh, nl, rows)
        return self._cache

    def enroll_skill(
        self,
        skill_id: str,
        centroid_embedding: Any,
        *,
        query_keys: Sequence[str] = (),
        role_key: str | None = None,
    ) -> bool:
        """Enroll a skill's 0-ULP ARGUS centroid and optional 64-bit key signatures (0 raw text stored)."""
        sid = string(skill_id)
        role = "skill_role:" + sid if role_key is None else string(role_key)
        if not sid or not role:
            raise ValueError("empty skill_id or role_key")
        cent = encode(centroid_embedding, self.dim)
        sid_norm = self._sid_norm_hash(sid)
        role_norm = self._sid_norm_hash(role)
        hashes = frozenset(keyhash64(q, key=self._hash_key) for q in query_keys)
        entry = _SkillEntry(role=role, centroid=cent, key_hashes=hashes)
        with self._lock, self.cstar._lock:
            self._sync()
            if (
                sid in self._skills
                or sid_norm in self._active_norm_sids
                or sid_norm in self._tombstoned_norm_sids
                or role_norm in self._active_norm_roles
                or role_norm in self._tombstoned_norm_roles
            ):
                return False
            if hashes & (self._tombstoned_key_hashes | self._excised_key_hashes):
                return False
            if self._tombstone_excised_centroids and self._tombstoned_centroids:
                c_full = cent.full()
                for tc in self._tombstoned_centroids:
                    sc_q36 = int(_q36(np.array([int(tc.full() @ c_full)], dtype=np.int64))[0])
                    if sc_q36 >= self._centroid_tombstone_cos_q36:
                        return False
            ok, _ = self.cstar.enroll(sid, role_key=role)
            if not ok:
                return False
            self._skills[sid] = entry
            self._active_norm_sids[sid_norm] = sid
            self._active_norm_roles[role_norm] = role
            for h64 in hashes:
                self._hash_to_sids.setdefault(h64, set()).add(sid)
            self._cache = None
            if self._calibrated_ood_vecs is not None:
                self._calibration_dirty = True
            self._revision = self.cstar.revision
            return True

    def hot_excise(self, skill_id: str) -> bool:
        """Irrevocably tombstone ``skill_id`` in ``C*`` and remove its live serving centroid + key hashes.

        Live serving lookups drop immediately; anti-reenrollment tombstones (normalized ID/role
        hashes, excised key hashes, and optional centroid tombstones) remain in audit state to
        block resurrection (`W1-10-S01-F07`). Learned OOD calibration floors refresh automatically
        against surviving centroids (`W1-10-S01-F02`).
        """
        sid = string(skill_id)
        with self._lock, self.cstar._lock:
            self._sync()
            prev_role = self.cstar.skill_roles.get(sid)
            self.cstar.excise(sid)
            self._tombstoned_norm_sids.add(self._sid_norm_hash(sid))
            self._synced_cstar_dead.add(sid)
            if prev_role is not None:
                self._tombstoned_norm_roles.add(self._sid_norm_hash(prev_role))
                self._synced_cstar_dead_roles.add(prev_role)
            erased = self._drop(sid)
            self._revision = self.cstar.revision
            return erased

    def calibrate_ood_floor(
        self,
        ood_embeddings: Sequence[Any],
        *,
        percentile_bps: int = 10000,
        apply: bool = True,
    ) -> int:
        """Calibrate an exact integer ``Q36`` OOD floor strictly from unlabeled negative embeddings.

        ``percentile_bps`` is an exact integer in basis points (``0..10000``, where ``10000`` =
        100th percentile = ``max + 1``), preserving zero floating-point arithmetic in ``ARGUS``.
        """
        if not ood_embeddings:
            raise ValueError("ood_embeddings must be non-empty")
        bps = integer(percentile_bps, 0, 10000)
        if type(apply) is not bool:
            raise ValueError("apply must be bool")
        with self._lock, self.cstar._lock:
            self._sync()
            if not self._skills:
                raise ValueError("cannot calibrate OOD floor on empty router")
            encoded_vecs = tuple(encode(emb, self.dim) for emb in ood_embeddings)
            floor = self._compute_ood_floor_locked(encoded_vecs, bps)
            if apply:
                self._ood_floor_q36 = floor
                self._calibrated_ood_vecs = encoded_vecs
                self._calibrated_ood_bps = bps
                self._calibration_dirty = False
            return floor

    def route(
        self,
        query: str,
        *,
        query_embedding: Any = None,
        ood_floor_q36: int | None = None,
        min_margin_q36: int | None = None,
    ) -> TwoStageRouteDecision:
        """Route a query task-free via Stage-1 ``KeyHash64`` -> Stage-2 ``ARGUS Q36`` + OOD gate."""
        h64 = keyhash64(query, key=self._hash_key)
        req_floor = None if ood_floor_q36 is None else integer(ood_floor_q36, -SCORE_LIMIT, SCORE_LIMIT + 1)
        req_margin = None if min_margin_q36 is None else integer(min_margin_q36, 0, 2 * SCORE_LIMIT)
        vec = None if query_embedding is None else encode(query_embedding, self.dim)
        with self._lock, self.cstar._lock:
            self._sync()
            self._refresh_learned_floor_locked()
            eff_floor = self._ood_floor_q36 if req_floor is None else req_floor
            eff_margin = self._min_margin_q36 if req_margin is None else req_margin
            if not self._skills:
                return TwoStageRouteDecision(None, "abstain_empty", None, None)
            # Stage 1: exact unique 64-bit key signature (zero raw text, zero answer bits)
            bucket = self._hash_to_sids.get(h64)
            if bucket is not None and len(bucket) == 1:
                sid = next(iter(bucket))
                return TwoStageRouteDecision(sid, "keyhash64", Q, Q)
            # Stage 2: 0-ULP ARGUS integer Q36 centroid scan + OOD floor/margin gate
            if vec is None:
                return TwoStageRouteDecision(None, "abstain_ood", None, None)
            cache = self._centroid_cache()
            if cache is None:
                return TwoStageRouteDecision(None, "abstain_empty", None, None)
            ids, mat, mat_f64, nh, nl, rows = cache
            k_top = min(2, len(ids))
            top, _ = dense36(
                mat,
                nh,
                nl,
                rows,
                vec,
                k_top,
                False,
                -SCORE_LIMIT,
                scan_mode=self._scan_mode,
                matrix_f64=mat_f64,
            )
            if not top:
                return TwoStageRouteDecision(None, "abstain_ood", None, None)
            best_idx, best_sc = top[0]
            margin = best_sc - top[1][1] if len(top) >= 2 else Q
            if best_sc < eff_floor or (len(top) >= 2 and margin < eff_margin):
                return TwoStageRouteDecision(None, "abstain_ood", best_sc, margin)
            return TwoStageRouteDecision(ids[best_idx], "argus_centroid", best_sc, margin)

    def storage_bytes_breakdown(self) -> dict[str, int]:
        """Exact logical payload byte accounting (`W1-10-S01-F07`).

        ``centroid_bytes``, ``keyhash64_bytes``, and ``total_bytes`` report live serving payloads
        (0 raw text/answer bytes). Anti-reenrollment tombstone payloads retained in audit memory
        are reported separately under ``retained_tombstone_centroid_bytes`` and
        ``retained_tombstone_keyhash_bytes``.
        """
        with self._lock, self.cstar._lock:
            self._sync()
            n_skills = len(self._skills)
            n_keys = sum(len(e.key_hashes) for e in self._skills.values())
            cent_bytes = n_skills * self.dim * 4  # hi int16 + lo int16
            key_bytes = n_keys * 8
            ret_cent_bytes = len(self._tombstoned_centroids) * self.dim * 4
            ret_key_bytes = len(self._tombstoned_key_hashes | self._excised_key_hashes) * 8
            return {
                "n_skills": n_skills,
                "n_key_hashes": n_keys,
                "centroid_bytes": cent_bytes,
                "keyhash64_bytes": key_bytes,
                "raw_text_bytes": 0,
                "total_bytes": cent_bytes + key_bytes,
                "retained_tombstone_centroid_bytes": ret_cent_bytes,
                "retained_tombstone_keyhash_bytes": ret_key_bytes,
            }

    def canonical_digest(self) -> str:
        """Order-independent serving digest (`Hot == Cold`, `DelSHA == 0`, zero tombstone leakage)."""
        with self._lock, self.cstar._lock:
            self._sync()
            self._refresh_learned_floor_locked()
            h = sha256(b"JUBILEE-TWOSTAGE-KEYHASH-ARGUS-V1\x00")

            def put(b: bytes) -> None:
                h.update(len(b).to_bytes(8, "little"))
                h.update(b)

            put(str(self.dim).encode("ascii"))
            put(self._hash_key)
            put(str(self._ood_floor_q36).encode("ascii"))
            put(str(self._min_margin_q36).encode("ascii"))
            put(str(len(self._skills)).encode("ascii"))
            for sid in sorted(self._skills):
                ent = self._skills[sid]
                put(sid.encode("utf-8"))
                put(ent.role.encode("utf-8"))
                put(ent.centroid.hi.astype("<i2", copy=False).tobytes())
                put(ent.centroid.lo.astype("<i2", copy=False).tobytes())
                put(b"".join(int(x).to_bytes(8, "little") for x in sorted(ent.key_hashes)))
            return h.hexdigest()
