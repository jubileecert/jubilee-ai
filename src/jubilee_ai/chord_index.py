# SPDX-License-Identifier: Apache-2.0
"""D01 CHORD + D07 Fixed-Anchor Exact/ANN Partitioning over Exact Q15 Geometry.

Provides:
  - Exact ties-to-even Q15 unit-sphere quantization (`quantize_q15` / `quantize`)
    with binary64-certified fast path and automatic arbitrary-precision integer fallback.
  - Exact integer Cauchy-Schwarz interval upper bound (`chord_bound` / `chord`)
    verified in `lean/JubileeChordD01.lean` (`chord_floor`, `prune_ties`, `interval_cut`).
  - `ChordHybridMemory`: Single-C* authority persistent Patricia-trie hybrid store
    combining exact BM25 + exact Q15 CHORD branch-and-bound retrieval (`Hot == Cold`).
  - `FixedAnchorChordIndex`: High-throughput `100k-1M`-ready immutable Epoch-0 pole
    partition index with lazy epoch-cached contiguous per-cell `int16` slabs, exact
    sub-block CHORD pruning, and 0-ULP bit-exact `binary64` DGEMV scoring (`d <= 65536`),
    supporting both exact 100%-recall retrieval (`exact=True`) and deterministic
    `Hot == Cold` (`DelSHA == 0`) Fixed-Anchor ANN probing (`exact=False, n_probe=P`).
  - `make_epoch0_poles(dim, n_poles, seed=0)`: Deterministic antipodal orthonormal
    Epoch-0 Q15 pole generator.

Zero `assert` statements (`python -O -B` safe). Pure NumPy + stdlib runtime.
"""
from __future__ import annotations

import atexit
import bisect
import ctypes
import hashlib
import hmac
import math
import os
import secrets
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from .audit_ledger import CStarTwoPhaseSemilattice
from .hybrid_memory import extract_structured_ids, tokenize_exact_bm25

Q15_SCALE: int = 32767
Q15_SCALE_SQ: int = Q15_SCALE * Q15_SCALE
S: int = Q15_SCALE
S2: int = Q15_SCALE_SQ
MAX_DIM: int = 65536
DEFAULT_SLAB_BLOCK_SIZE: int = 256

_FAST_QUANT_DTYPES = (
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
    np.dtype(np.int8),
    np.dtype(np.int16),
    np.dtype(np.int32),
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.uint32),
)


def _string(s: Any, empty: bool = False) -> str:
    if type(s) is not str or (not empty and not s):
        raise ValueError("expected UTF-8 string")
    s.encode("utf8")
    return s


def _key(s: str) -> bytes:
    """Prefix-free byte key preserving lexicographical UTF-8 order even for embedded NUL."""
    return s.encode("utf8").replace(b"\0", b"\0\xff") + b"\0\0"


def _number(z: Any) -> float:
    if type(z) not in (float, int) or not math.isfinite(z):
        raise ValueError("finite scalar required")
    f = float(z)
    return 0.0 if f == 0.0 else f


def _nat(z: Any) -> int:
    if type(z) is not int or z < 0:
        raise ValueError("nonnegative integer required")
    return z


def _quantize_q15_exact_bigint(a: np.ndarray) -> np.ndarray:
    """Exact arbitrary-precision integer midpoint rounding of S*x_i/||x||_2, ties to even."""
    if a.dtype.kind == "f":
        if not np.isfinite(a).all():
            raise ValueError("nonfinite vector")
        ratios = [float(x).as_integer_ratio() for x in a]
        den = max(t for _, t in ratios)
        xs = [m * (den // t) for m, t in ratios]
    else:
        xs = [int(x) for x in a]
    norm2 = sum(x * x for x in xs)
    if not norm2:
        raise ValueError("zero vector")
    out: List[int] = []
    for x in xs:
        n = S2 * x * x
        u = math.isqrt(n // norm2)
        gap = 4 * n - (2 * u + 1) ** 2 * norm2
        u += int(gap > 0 or (gap == 0 and u % 2 == 1))
        out.append(-u if x < 0 else u)
    res = np.array(out, dtype=np.int16)
    res.setflags(write=False)
    return res


def quantize_q15(v: Any, dim: Optional[int] = None) -> np.ndarray:
    """Correctly round ``S * x_i / sqrt(sum x_j^2)`` to Q15 ``int16`` (ties to even).

    Uses a binary64 fast path (exact power-of-two ``ldexp`` scaling plus a half-integer
    clearance guard of ``>= 1e-6`` for ``dim <= 4096`` and ``>= 1e-5`` for
    ``4096 < dim <= 65536``) and falls back automatically to exact arbitrary-precision
    integer midpoint tests for any boundary, subnormal, extreme-exponent, or 64-bit integer input.
    """
    a = np.asarray(v)
    if a.dtype.kind not in "fiu" or a.dtype.itemsize > 8:
        raise ValueError("invalid embedding")
    if dim is not None:
        if type(dim) is not int or not 1 <= dim <= MAX_DIM:
            raise ValueError("invalid dimension")
        if a.size != dim:
            raise ValueError("invalid embedding")
    else:
        if not 1 <= a.size <= MAX_DIM:
            raise ValueError("invalid embedding")
    a = a.reshape(-1)
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError("nonfinite vector")
    if not np.any(a):
        raise ValueError("zero vector")

    if a.dtype in _FAST_QUANT_DTYPES:
        af = a.astype(np.float64, copy=False)
        abs_af = np.abs(af)
        max_abs = float(abs_af.max())
        if 1e-100 <= max_abs <= 1e100:
            floor_abs = max_abs * 1e-100
            if bool(np.all((abs_af == 0.0) | (abs_af >= floor_abs))):
                _, exp = math.frexp(max_abs)
                scaled = np.ldexp(af, -exp)
                norm2_f = float(np.dot(scaled, scaled))
                if norm2_f > 0.0 and math.isfinite(norm2_f):
                    y = (float(S) / math.sqrt(norm2_f)) * scaled
                    abs_y = np.abs(y)
                    rounded_abs = np.rint(abs_y)
                    half_tol = 0.499999 if a.size <= 4096 else 0.49999
                    if (
                        float(np.abs(abs_y - rounded_abs).max()) <= half_tol
                        and float(rounded_abs.max()) <= float(S)
                    ):
                        res = np.copysign(rounded_abs, af).astype(np.int16)
                        res.setflags(write=False)
                        return res

    return _quantize_q15_exact_bigint(a)


quantize = quantize_q15


def _quantize_q15_batch(vecs: np.ndarray, dim: int) -> np.ndarray:
    """Batch exact Q15 quantization, bit-identical to row-wise ``quantize_q15``."""
    arr = np.asarray(vecs)
    if arr.ndim != 2 or arr.shape[1] != dim or arr.dtype.kind not in "fiu" or arr.dtype.itemsize > 8:
        raise ValueError("invalid batch embeddings")
    n = arr.shape[0]
    if n == 0:
        out = np.empty((0, dim), dtype=np.int16)
        out.setflags(write=False)
        return out
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError("nonfinite vector")

    out = np.empty((n, dim), dtype=np.int16)
    if arr.dtype not in _FAST_QUANT_DTYPES:
        for i in range(n):
            out[i] = _quantize_q15_exact_bigint(arr[i])
        out.setflags(write=False)
        return out

    af = arr.astype(np.float64, copy=False)
    abs_af = np.abs(af)
    max_abs = abs_af.max(axis=1)
    if bool(np.any(max_abs == 0.0)):
        raise ValueError("zero vector")

    in_range = (max_abs >= 1e-100) & (max_abs <= 1e100)
    floor_abs = (max_abs * 1e-100)[:, None]
    well_scaled = in_range & np.all((abs_af == 0.0) | (abs_af >= floor_abs), axis=1)

    fast_idx = np.flatnonzero(well_scaled)
    fallback_idx = list(np.flatnonzero(~well_scaled).tolist())

    if fast_idx.size > 0:
        sub = af[fast_idx]
        _, exps = np.frexp(max_abs[fast_idx])
        scaled = np.ldexp(sub, -exps[:, None])
        norm2 = np.einsum("ij,ij->i", scaled, scaled)
        inv_norm = float(S) / np.sqrt(norm2)
        y = scaled * inv_norm[:, None]
        abs_y = np.abs(y)
        rounded_abs = np.rint(abs_y)
        half_tol = 0.499999 if dim <= 4096 else 0.49999
        safe = (
            (np.abs(abs_y - rounded_abs).max(axis=1) <= half_tol)
            & (rounded_abs.max(axis=1) <= float(S))
        )
        ok_pos = np.flatnonzero(safe)
        if ok_pos.size > 0:
            out[fast_idx[ok_pos]] = np.copysign(rounded_abs[ok_pos], sub[ok_pos]).astype(np.int16)
        bad_pos = np.flatnonzero(~safe)
        if bad_pos.size > 0:
            fallback_idx.extend(fast_idx[bad_pos].tolist())

    for i in fallback_idx:
        out[i] = _quantize_q15_exact_bigint(arr[i])

    out.setflags(write=False)
    return out


def dot_q15(x: np.ndarray, y: np.ndarray) -> int:
    """Exact int64 inner product of two Q15 int16 vectors (d <= 65536)."""
    return int(np.einsum("i,i->", x, y, dtype=np.int64, optimize=False))


dot = dot_q15


def _signsq(a: int) -> int:
    return a * abs(a)


def chord_bound(a: int, c: int, q2: int, r2: int, lo: int, hi: int) -> int:
    """Exact integer Cauchy-Schwarz upper bound over projection interval ``[lo, hi]``.

    Valid for positive, zero, and negative scores. ``c`` is the squared pole norm
    (``c > 0``), ``a = pole @ q``, ``q2 = q @ q``, ``r2 >= x @ x``, and
    ``lo <= pole @ x <= hi``.
    """
    if c <= 0:
        raise ValueError("positive squared pole norm required")
    if q2 < 0 or r2 < 0:
        raise ValueError("squared norms q2 and r2 must be non-negative")
    if lo > hi:
        raise ValueError("projection interval must satisfy lo <= hi")
    if a * a > c * q2:
        raise ValueError("Cauchy-Schwarz violated: a*a > c*q2")
    p_max = math.isqrt(c * r2)
    if lo > p_max or hi < -p_max:
        raise ValueError(
            "Cauchy-Schwarz violated: projection interval disjoint from [-sqrt(c*r2), sqrt(c*r2)]"
        )
    target = _signsq(a) * r2
    if _signsq(lo) * q2 > target:
        p = lo
    elif _signsq(hi) * q2 < target:
        p = hi
    else:
        return math.isqrt(q2 * r2)
    return (a * p + math.isqrt((c * q2 - a * a) * (c * r2 - p * p))) // c


chord = chord_bound


def block_chord_bound(
    angles: Sequence[int],
    norms: Sequence[int],
    q2s: Sequence[int],
    r2s: Sequence[int],
    los: Sequence[int],
    his: Sequence[int],
) -> int:
    """Exact integer multi-block Cauchy-Schwarz upper bound over disjoint coordinate blocks.

    Summing ``chord_bound`` across disjoint coordinate blocks ``0..B-1`` yields a provably
    sound exact integer upper bound on ``q @ x`` (verified by ``block_chord_sum`` in
    ``lean/JubileeChordD01.lean``).
    """
    n_blk = len(angles)
    if (
        n_blk == 0
        or len(norms) != n_blk
        or len(q2s) != n_blk
        or len(r2s) != n_blk
        or len(los) != n_blk
        or len(his) != n_blk
    ):
        raise ValueError("all block parameter sequences must have matching positive length")
    total = 0
    for b in range(n_blk):
        c_b = int(norms[b])
        q2_b = int(q2s[b])
        r2_b = int(r2s[b])
        if c_b > 0:
            total += chord_bound(int(angles[b]), c_b, q2_b, r2_b, int(los[b]), int(his[b]))
        else:
            total += math.isqrt(q2_b * r2_b)
    return total


def prefix_tail_bound(head_dot: int, q_tail_r2: int, x_tail_r2: int) -> int:
    """Exact integer prefix-tail Cauchy-Schwarz bound ``head_dot + isqrt(q_tail_r2 * x_tail_r2)``.

    Verified by ``prefix_tail_bound`` in ``lean/JubileeChordD01.lean``.
    """
    if q_tail_r2 < 0 or x_tail_r2 < 0:
        raise ValueError("squared tail norms must be non-negative")
    return int(head_dot) + math.isqrt(int(q_tail_r2) * int(x_tail_r2))


def hi8_chord_bound(
    coarse_dot: int,
    shift_x: int,
    shift_q: int,
    eq2: int,
    h2x: int,
    q2: int,
    ex2: int,
) -> int:
    """Exact integer shift-adaptive ``int8`` high-byte Cauchy-Schwarz upper bound.

    For decompositions ``x = (h_x << shift_x) + r_x`` and ``q = (h_q << shift_q) + r_q``,
    ``q @ x <= ((h_q @ h_x) << (shift_x + shift_q)) + (isqrt(eq2 * h2x) << shift_x) + isqrt(q2 * ex2)``
    (verified by ``hi8_shift_bound`` in ``lean/JubileeChordD01.lean``).
    """
    if shift_x < 0 or shift_q < 0 or eq2 < 0 or h2x < 0 or q2 < 0 or ex2 < 0:
        raise ValueError("shifts and squared norms must be non-negative")
    return (
        (int(coarse_dot) << (shift_x + shift_q))
        + (math.isqrt(int(eq2) * int(h2x)) << shift_x)
        + math.isqrt(int(q2) * int(ex2))
    )


def _isqrt_ceil_u64(n: int) -> int:
    if n <= 0:
        return 0
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def _isqrt_ceil_u64_vec(arr_u64: np.ndarray) -> np.ndarray:
    """Exact integer ceil(sqrt(n)) for uint64/int64 vector (bit-identical to C99 & CUDA)."""
    a = np.asarray(arr_u64, dtype=np.int64)
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r = np.maximum(0, r)
    while True:
        over = (r * r) > a
        if not bool(np.any(over)):
            break
        r = np.where(over, r - 1, r)
    while True:
        under = ((r + 1) * (r + 1)) <= a
        if not bool(np.any(under)):
            break
        r = np.where(under, r + 1, r)
    exact_sq = (r * r) == a
    out = np.where(exact_sq, r, r + 1)
    return out.astype(np.uint32)


_NATIVE_CHORD_CACHE: Dict[str, Optional[ctypes.CDLL]] = {}
_NATIVE_CHORD_LOCK = threading.Lock()
_NATIVE_CHORD_TEMPDIRS: List[str] = []


def _cleanup_native_chord_tempdirs() -> None:
    for td in list(_NATIVE_CHORD_TEMPDIRS):
        try:
            shutil.rmtree(td, ignore_errors=True)
        except OSError:
            pass


atexit.register(_cleanup_native_chord_tempdirs)


def _load_verified_chord_cdll(lib_path: Path, expected_size: int, expected_sha256: str) -> Optional[ctypes.CDLL]:
    """Load a freshly compiled CHORD binary using pinned-handle SHA-256 verification (`W2-09-S04-F03`).

    Rejects symlinks, NTFS reparse points/junctions, hardlinks (`st_nlink > 1`), and concurrent
    modifications (holding `FILE_SHARE_READ` on Windows or `O_NOFOLLOW` fd on POSIX across `CDLL`).
    """
    path = lib_path.absolute()
    try:
        if path.resolve(strict=True) != path:
            return None
        st = os.lstat(str(path))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            return None
        if os.name == "nt" and bool(getattr(st, "st_file_attributes", 0) & 0x0400):
            return None
    except OSError:
        return None

    if os.name == "nt":
        import _winapi
        import msvcrt

        try:
            # FILE_SHARE_READ only: blocks concurrent write-race TOCTOU until LoadLibrary maps the image.
            handle = _winapi.CreateFile(
                str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 128, 0
            )
            with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb") as stream:
                fst = os.fstat(stream.fileno())
                if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                    return None
                data = stream.read(expected_size + 1)
                if len(data) != expected_size or not hmac.compare_digest(
                    hashlib.sha256(data).hexdigest(), expected_sha256
                ):
                    return None
                return ctypes.CDLL(str(path))
        except OSError:
            return None

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                return None
            chunks: List[bytes] = []
            remaining = expected_size + 1
            while remaining > 0:
                chunk = os.read(fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) != expected_size or not hmac.compare_digest(
                hashlib.sha256(data).hexdigest(), expected_sha256
            ):
                return None
            # path lives in a process-private 0o700 dir with a unique random filename; verify inode match
            # and load by unique path (never /proc/self/fd/{fd}, which aliases in glibc dlopen!).
            lst = os.lstat(str(path))
            if (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino) or lst.st_nlink > 1:
                return None
            os.chmod(str(path), 0o500)
            return ctypes.CDLL(str(path))
        finally:
            os.close(fd)
    except OSError:
        return None


def load_native_chord_lib(compiler: Optional[str] = None) -> Optional[ctypes.CDLL]:
    """Optionally compile and load freestanding C99 ``csrc/jubilee_chord.c`` in a private directory.

    NEVER trusts pre-existing binaries in shared ``%TEMP%`` (`W2-09-S04-F03`). Compiles into a fresh
    private process-owned directory with a unique random filename and loads with strict
    ``resolve(strict=True)`` + ``FILE_SHARE_READ`` / ``O_NOFOLLOW`` SHA-256 pinning, failing closed
    to ``None`` (pure-NumPy offline mode) on any anomaly.
    """
    cache_key = compiler or "__auto__"
    with _NATIVE_CHORD_LOCK:
        if cache_key in _NATIVE_CHORD_CACHE:
            return _NATIVE_CHORD_CACHE[cache_key]

        c_src = Path(__file__).resolve().parent / "csrc" / "jubilee_chord.c"
        try:
            if not c_src.is_file() or c_src.resolve(strict=True) != c_src.absolute():
                _NATIVE_CHORD_CACHE[cache_key] = None
                return None
            st_src = os.lstat(str(c_src))
            if stat.S_ISLNK(st_src.st_mode) or not stat.S_ISREG(st_src.st_mode):
                _NATIVE_CHORD_CACHE[cache_key] = None
                return None
            src_bytes = c_src.read_bytes()
        except OSError:
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        cc_candidates: List[str] = []
        if compiler:
            resolved_cc = shutil.which(compiler)
            if resolved_cc:
                cc_candidates.append(resolved_cc)
            elif Path(compiler).is_file():
                cc_candidates.append(compiler)
        else:
            for name in ("clang", "gcc", "cc"):
                found = shutil.which(name)
                if found:
                    cc_candidates.append(found)
            elan_root = Path.home() / ".elan" / "toolchains"
            if elan_root.is_dir():
                clang_name = "clang.exe" if os.name == "nt" else "clang"
                for tc in sorted(elan_root.iterdir(), reverse=True):
                    cand = tc / "bin" / clang_name
                    if cand.is_file():
                        cc_candidates.append(str(cand))

        if not cc_candidates:
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        suffix = ".dll" if os.name == "nt" else ".so"
        src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
        try:
            priv_dir = Path(tempfile.mkdtemp(prefix="jubilee_chord_priv_")).resolve(strict=True)
            _NATIVE_CHORD_TEMPDIRS.append(str(priv_dir))
            if os.name != "nt":
                os.chmod(str(priv_dir), 0o700)
        except OSError:
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        lib_path = priv_dir / f"jubilee_chord_{src_hash}_{secrets.token_hex(8)}{suffix}"
        compiled = False
        expected_size = 0
        expected_sha = ""
        for cc in cc_candidates:
            for extra_flags in (["-march=native", "-fopenmp"], ["-march=native"], []):
                cmd = [cc, "-std=c99", "-O3", *extra_flags, "-shared"]
                if os.name != "nt":
                    cmd.append("-fPIC")
                cmd.extend([str(c_src), "-o", str(lib_path)])
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                except OSError:
                    continue
                if proc.returncode == 0 and lib_path.is_file():
                    try:
                        bin_bytes = lib_path.read_bytes()
                        if len(bin_bytes) > 0:
                            expected_size = len(bin_bytes)
                            expected_sha = hashlib.sha256(bin_bytes).hexdigest()
                            compiled = True
                            break
                    except OSError:
                        continue
            if compiled:
                break

        if not compiled:
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        lib = _load_verified_chord_cdll(lib_path, expected_size, expected_sha)
        if lib is None:
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        try:
            p = ctypes.c_void_p
            u32 = ctypes.c_uint32
            i64 = ctypes.c_int64
            lib.chord_omp_max_threads.argtypes = []
            lib.chord_omp_max_threads.restype = ctypes.c_int
            lib.chord_pack_hi8_adaptive.argtypes = [p, u32, u32, p, p, p, p]
            lib.chord_pack_hi8_adaptive.restype = ctypes.c_int
            lib.chord_scan_hi8_adaptive.argtypes = [p, p, p, p, p, p, u32, u32, u32, i64, p, p, p]
            lib.chord_scan_hi8_adaptive.restype = ctypes.c_int
            lib.chord_pack_hi4_adaptive.argtypes = [p, u32, u32, p, p, p, p]
            lib.chord_pack_hi4_adaptive.restype = ctypes.c_int
            lib.chord_scan_hi4_hi8_cascade.argtypes = [
                p, p, p, p, p, p, p, p, p, p, u32, u32, u32, i64, p, p, p, p,
            ]
            lib.chord_scan_hi4_hi8_cascade.restype = ctypes.c_int
            lib.chord_ghost_calibrate_exact_c99.argtypes = [
                p, p, p, p, p, p, p, p, p, u32, u32, p, p,
            ]
            lib.chord_ghost_calibrate_exact_c99.restype = ctypes.c_int
        except (OSError, AttributeError):
            _NATIVE_CHORD_CACHE[cache_key] = None
            return None

        _NATIVE_CHORD_CACHE[cache_key] = lib
        return lib


def pack_hi4_adaptive_per_row(
    mat_i16: np.ndarray,
    native_lib: Optional[ctypes.CDLL] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack Q15 ``int16`` matrix ``(N, d)`` into 0.5 byte/dim offset-8 ``hi4`` nibbles.

    Uses per-vector shift ``s4 in {9, 10, 11, 12, 13}`` keeping ``h4 in [-7, +7]`` (nibble
    ``h4 + 8 in [1, 15]``). Bit-identical between pure NumPy and C99 ``chord_pack_hi4_adaptive``.
    """
    arr = np.ascontiguousarray(mat_i16, dtype=np.int16)
    n, d = arr.shape
    d_bytes = (d + 1) >> 1
    if n == 0:
        return (
            np.empty((0, d_bytes), dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
        )
    if native_lib is not None:
        h4 = np.empty((n, d_bytes), dtype=np.uint8)
        s4 = np.empty(n, dtype=np.uint8)
        sq_h4 = np.empty(n, dtype=np.uint32)
        sq_e4 = np.empty(n, dtype=np.uint32)
        rc = native_lib.chord_pack_hi4_adaptive(
            arr.ctypes.data, int(n), int(d),
            h4.ctypes.data, s4.ctypes.data, sq_h4.ctypes.data, sq_e4.ctypes.data,
        )
        if rc == 0:
            return h4, s4, sq_h4, sq_e4

    m32 = arr.astype(np.int32)
    mabs = np.abs(m32).max(axis=1)
    s4 = np.full(n, 13, dtype=np.uint8)
    s4 = np.where(((mabs + 2048) >> 12) <= 7, 12, s4).astype(np.uint8)
    s4 = np.where(((mabs + 1024) >> 11) <= 7, 11, s4).astype(np.uint8)
    s4 = np.where(((mabs + 512) >> 10) <= 7, 10, s4).astype(np.uint8)
    s4 = np.where(((mabs + 256) >> 9) <= 7, 9, s4).astype(np.uint8)

    s_col = s4.astype(np.int32)[:, None]
    half_col = 1 << (s_col - 1)
    q4 = np.clip((m32 + half_col) >> s_col, -7, 7)
    rem = m32 - (q4 << s_col)
    q64 = q4.astype(np.int64)
    r64 = rem.astype(np.int64)
    h2 = np.einsum("ij,ij->i", q64, q64)
    e2 = np.einsum("ij,ij->i", r64, r64)

    nibs = (q4 + 8).astype(np.uint8)
    if d & 1:
        pad = np.full((n, 1), 8, dtype=np.uint8)
        nibs = np.concatenate([nibs, pad], axis=1)
    h4 = (nibs[:, 0::2] | (nibs[:, 1::2] << 4)).astype(np.uint8)
    return h4, s4, _isqrt_ceil_u64_vec(h2), _isqrt_ceil_u64_vec(e2)


def _pack_hi8_adaptive_per_row(
    mat_i16: np.ndarray,
    native_lib: Optional[ctypes.CDLL] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack Q15 ``int16`` matrix ``(N, d)`` using per-vector shift ``s_i in {5, 6, 7, 8}``.

    Returns ``(hi8_i8, shifts_u8, sq_h2_u32, sq_e2_u32)``, bit-identical between pure
    NumPy and C99 ``chord_pack_hi8_adaptive``.
    """
    arr = np.ascontiguousarray(mat_i16, dtype=np.int16)
    n, d = arr.shape
    if n == 0:
        return (
            np.empty((0, d), dtype=np.int8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
        )
    if native_lib is not None:
        h8 = np.empty((n, d), dtype=np.int8)
        shifts = np.empty(n, dtype=np.uint8)
        sq_h2 = np.empty(n, dtype=np.uint32)
        sq_e2 = np.empty(n, dtype=np.uint32)
        rc = native_lib.chord_pack_hi8_adaptive(
            arr.ctypes.data,
            int(n),
            int(d),
            h8.ctypes.data,
            shifts.ctypes.data,
            sq_h2.ctypes.data,
            sq_e2.ctypes.data,
        )
        if rc == 0:
            return h8, shifts, sq_h2, sq_e2

    m32 = arr.astype(np.int32)
    mabs = np.abs(m32).max(axis=1)
    shifts = np.full(n, 8, dtype=np.uint8)
    shifts = np.where(((mabs + 64) >> 7) <= 127, 7, shifts).astype(np.uint8)
    shifts = np.where(((mabs + 32) >> 6) <= 127, 6, shifts).astype(np.uint8)
    shifts = np.where(((mabs + 16) >> 5) <= 127, 5, shifts).astype(np.uint8)

    s_col = shifts.astype(np.int32)[:, None]
    half_col = 1 << (s_col - 1)
    h8 = np.clip((m32 + half_col) >> s_col, -127, 127).astype(np.int8)
    rem = m32 - (h8.astype(np.int32) << s_col)
    h64 = h8.astype(np.int64)
    r64 = rem.astype(np.int64)
    h2 = np.einsum("ij,ij->i", h64, h64)
    e2 = np.einsum("ij,ij->i", r64, r64)
    return h8, shifts, _isqrt_ceil_u64_vec(h2), _isqrt_ceil_u64_vec(e2)


def _pick_hi8_shift(mat_i16: np.ndarray) -> int:
    """Deterministically choose the tightest shift s in {5, 6, 7, 8} keeping |hi8| <= 127."""
    if mat_i16.size == 0:
        return 8
    mabs = int(np.abs(mat_i16.astype(np.int32)).max())
    for s in (5, 6, 7, 8):
        if ((mabs + (1 << (s - 1))) >> s) <= 127:
            return s
    return 8


def _pack_hi8_matrix(mat_i16: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Pack Q15 int16 matrix (N, d) into exact shift-adaptive int8 hi + exact residual norms."""
    s = _pick_hi8_shift(mat_i16)
    half = 1 << (s - 1)
    m32 = mat_i16.astype(np.int32)
    h8 = np.clip((m32 + half) >> s, -127, 127).astype(np.int8)
    rem = m32 - (h8.astype(np.int32) << s)
    rem64 = rem.astype(np.int64)
    h64 = h8.astype(np.int64)
    e2 = np.einsum("ij,ij->i", rem64, rem64)
    h2 = np.einsum("ij,ij->i", h64, h64)
    return s, h8, e2, h2


def _make_block_slices(dim: int, n_blocks: int) -> Tuple[Tuple[int, int], ...]:
    if type(n_blocks) is not int or not 1 <= n_blocks <= dim:
        raise ValueError(f"n_blocks must be int in [1, {dim}]")
    base = dim // n_blocks
    extra = dim % n_blocks
    slices: List[Tuple[int, int]] = []
    pos = 0
    for b in range(n_blocks):
        w = base + (1 if b < extra else 0)
        slices.append((pos, pos + w))
        pos += w
    return tuple(slices)


def make_epoch0_public_basis(
    public_anchor_embeddings: Any,
    *,
    dim: Optional[int] = None,
    n_poles: int = 128,
    subspace_dim: int = 64,
    seed: int = 0,
    skip_mean_axis: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a 100% corpus-independent Epoch-0 orthonormal basis + balanced subspace poles.

    Computes a sign-canonicalized full SVD right-singular basis ``V^T`` strictly from
    Epoch-0 public concept embeddings (never touching any enrolled or deleted corpus
    record), preserving exact ``Hot == Cold`` (``DelSHA == 0``). Places ``n_poles``
    balanced antipodal orthonormal poles inside the centered top-``subspace_dim`` rotated
    subspace (skipping the anisotropic mean cone coordinate 0 by default when
    ``skip_mean_axis=True`` and ``subspace_dim < dim``) so cells remain load-balanced
    on anisotropic transformer embeddings like ``BGE-M3``.

    Returns ``(basis_f64, poles_i16)`` (both immutable read-only arrays).
    """
    if isinstance(public_anchor_embeddings, np.ma.MaskedArray):
        raise ValueError("public_anchor_embeddings must not be a MaskedArray")
    arr = np.asarray(public_anchor_embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or not np.isfinite(arr).all():
        raise ValueError("public_anchor_embeddings must be a finite 2D array (M, dim)")
    d = int(arr.shape[1]) if dim is None else dim
    if type(d) is not int or not 1 <= d <= MAX_DIM or arr.shape[1] != d:
        raise ValueError("invalid dimension")
    if type(n_poles) is not int or n_poles < 1:
        raise ValueError("n_poles must be positive int")
    if type(subspace_dim) is not int or not 1 <= subspace_dim <= d:
        raise ValueError(f"subspace_dim must be int in [1, {d}]")
    if type(seed) is not int or not -(1 << 63) <= seed < (1 << 63):
        raise ValueError("seed must be signed 64-bit int")
    if type(skip_mean_axis) is not bool:
        raise ValueError("skip_mean_axis must be bool")

    # Row-normalize public anchors before SVD with overflow/underflow-safe inf-norm scaling
    row_max = np.max(np.abs(arr), axis=1, keepdims=True)
    valid = row_max[:, 0] > 0.0
    if not bool(np.any(valid)):
        raise ValueError("public_anchor_embeddings must contain at least one nonzero row")
    scaled = arr[valid] / row_max[valid]
    normed = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)

    _, _, vt = np.linalg.svd(normed, full_matrices=True)
    # Canonicalize each row sign by largest-magnitude coordinate for cross-platform determinism
    basis = np.array(vt, dtype=np.float64, order="C", copy=True)
    for row_idx in range(d):
        piv = int(np.argmax(np.abs(basis[row_idx])))
        if basis[row_idx, piv] < 0.0:
            basis[row_idx] = -basis[row_idx]
    basis[basis == 0.0] = 0.0
    basis.setflags(write=False)

    # Place balanced antipodal poles orthogonal to the mean cone (axis 0) when possible
    offset = 1 if (skip_mean_axis and subspace_dim < d) else 0
    sub_poles = make_epoch0_poles(subspace_dim, n_poles, seed=seed)
    full_poles = np.zeros((n_poles, d), dtype=np.int16)
    full_poles[:, offset : offset + subspace_dim] = sub_poles
    full_poles.setflags(write=False)
    return basis, full_poles


def make_epoch0_poles(dim: int, n_poles: int, seed: int = 0) -> np.ndarray:
    """Deterministically generate ``n_poles`` antipodal orthonormal Epoch-0 Q15 poles.

    Each block builds an orthonormal frame via sign-canonicalized reduced QR (or
    bounded-width orthogonal frames for very high dimensions) and emits both ``+U``
    and ``-U`` so every vector hemisphere achieves nonnegative maximum pole projection.
    Returned array is immutable ``int16`` of shape ``(n_poles, dim)``.
    """
    if type(dim) is not int or not 1 <= dim <= MAX_DIM:
        raise ValueError("dim must be int in [1, 65536]")
    if type(n_poles) is not int or n_poles < 1:
        raise ValueError("n_poles must be positive int")
    if type(seed) is not int or not -(1 << 63) <= seed < (1 << 63):
        raise ValueError("seed must be signed 64-bit int")

    seed_hash = hashlib.sha256(
        b"Jubilee-CHORD-Epoch0-Poles-v1\0"
        + struct.pack(">QQq", dim, n_poles, seed)
    ).digest()
    seed_int = int.from_bytes(seed_hash[:16], "big")
    rng = np.random.Generator(np.random.PCG64(seed_int))

    max_qr_cols = max(1, min(dim, 256, int(math.isqrt(max(1, 32_000_000 // dim)))))
    poles_f64: List[np.ndarray] = []
    remaining = n_poles

    while remaining > 0:
        pair_need = (remaining + 1) // 2
        cols = min(max_qr_cols, pair_need)
        if dim == 1:
            u_block = np.ones((1, 1), dtype=np.float64)
            cols = 1
        else:
            raw = rng.standard_normal((dim, cols))
            q_mat, r_mat = np.linalg.qr(raw, mode="reduced")
            diag_r = np.diag(r_mat)
            signs = np.where(diag_r < 0.0, -1.0, 1.0)
            u_block = (q_mat * signs[None, :]).T  # shape (cols, dim)
        take_pos = min(cols, remaining)
        poles_f64.append(u_block[:take_pos])
        remaining -= take_pos
        if remaining > 0:
            take_neg = min(cols, remaining)
            poles_f64.append(-u_block[:take_neg])
            remaining -= take_neg

    stacked = np.vstack(poles_f64)
    return _quantize_q15_batch(stacked, dim)


# ---------------------------------------------------------------------------
# D01 Persistent Patricia-Trie CHORD Hybrid Memory
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class _Node:
    key: bytes
    bit: int
    left: Any
    right: Any
    value: Any
    lo: int
    hi: int
    r2: int
    first: str
    size: int


def _leaf(key: bytes, value: Any, sid: str = "", p: int = 0, r2: int = 0) -> _Node:
    return _Node(key, -1, None, None, value, p, p, r2, sid, 1)


def _join(b: int, x: Optional[_Node], y: Optional[_Node]) -> Optional[_Node]:
    if x is None:
        return y
    if y is None:
        return x
    return _Node(
        x.key,
        b,
        x,
        y,
        None,
        min(x.lo, y.lo),
        max(x.hi, y.hi),
        max(x.r2, y.r2),
        min(x.first, y.first),
        x.size + y.size,
    )


def _diff(x: bytes, y: bytes) -> int:
    for i, (s, t) in enumerate(zip(x, y)):
        if s != t:
            return i * 8 + 8 - (s ^ t).bit_length()
    if x != y:
        raise ValueError("non-prefix-free key")
    return -1


def _one(k: bytes, b: int) -> int:
    return int(b // 8 < len(k) and bool(k[b // 8] & (128 >> (b % 8))))


def _seek(t: Optional[_Node], k: bytes) -> Optional[_Node]:
    while t is not None and t.bit >= 0:
        t = t.right if _one(k, t.bit) else t.left
    return t


def _get(t: Optional[_Node], k: bytes) -> Any:
    x = _seek(t, k)
    return x.value if x is not None and x.key == k else None


def _edit(t: Optional[_Node], k: bytes, leaf: Optional[_Node]) -> Optional[_Node]:
    if t is None:
        return leaf
    found = _seek(t, k)
    if found is None:
        return leaf
    b = _diff(found.key, k)
    if b >= 0 and leaf is None:
        return t
    path: List[Tuple[_Node, int]] = []
    cur: _Node = t
    while cur.bit >= 0 and (b < 0 or cur.bit < b):
        right = _one(k, cur.bit)
        path.append((cur, right))
        cur = cur.right if right else cur.left
    if b >= 0:
        leaf = _join(b, cur, leaf) if _one(k, b) else _join(b, leaf, cur)
    for parent, right in reversed(path):
        leaf = (
            _join(parent.bit, parent.left, leaf)
            if right
            else _join(parent.bit, leaf, parent.right)
        )
    return leaf


def _put(t: Optional[_Node], k: bytes, v: Any) -> Optional[_Node]:
    return _edit(t, k, None if v is None else _leaf(k, v))


def _walk(t: Optional[_Node], internal: bool = False) -> Iterator[_Node]:
    todo = [t] if t is not None else []
    while todo:
        x = todo.pop()
        if internal or x.bit < 0:
            yield x
        if x.bit >= 0:
            todo.extend((x.right, x.left))


class _Cursor:
    def __init__(self, t: _Node, f: int) -> None:
        self.f = f
        self.stack: List[_Node] = [t]
        self._descend()

    def _descend(self) -> None:
        while self.stack and self.stack[-1].bit >= 0:
            t = self.stack.pop()
            self.stack.extend((t.right, t.left))

    def pop(self) -> Any:
        node = self.stack.pop()
        self._descend()
        return node.value


@dataclass(slots=True, frozen=True)
class _Doc:
    sid: str
    role: str
    text: str
    answer: str
    tf: Dict[str, int]
    length: int
    x: Optional[np.ndarray]
    cell: int
    projection: int


def _add_topk(top: List[Tuple[Any, str]], limit: int, score: Any, sid: str) -> None:
    bisect.insort(top, (-score, sid))
    if len(top) > limit:
        top.pop()


def _bm(idf: float, f: int, length: int, avg: float) -> float:
    return idf * (float(f) * 2.5) / (float(f) + 1.5 * (0.25 + 0.75 * (length / avg)))


class ChordHybridMemory:
    """Single-C* authority Patricia-trie hybrid store (exact BM25 + exact Q15 CHORD).

    Maintains persistent Patricia tries over documents, BM25 postings, and fixed
    Epoch-0 Q15 pole cells. Guarantees ``Hot == Cold`` (``DelSHA == 0``), sticky C*
    non-resurrection, and bit-exact dense equivalence against flat int64 scan.
    """

    def __init__(
        self,
        dim_e: int,
        *,
        poles: Optional[Any] = None,
        n_poles: int = 16,
        pole_seed: int = 0,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        bm25_ood_threshold: float = 0.0,
        dense_ood_threshold: float = 0.50,
    ) -> None:
        self.dim = _nat(dim_e)
        if not 1 <= self.dim <= MAX_DIM:
            raise ValueError("invalid dimension")
        if poles is None:
            self.poles = make_epoch0_poles(self.dim, n_poles, seed=pole_seed)
        else:
            pole_rows = [quantize_q15(a, self.dim) for a in poles]
            if not pole_rows:
                raise ValueError("at least one pole is required")
            self.poles = np.stack(pole_rows)
            self.poles.setflags(write=False)
        self._norms: List[int] = [dot_q15(a, a) for a in self.poles]
        self._cells: List[Optional[_Node]] = [None] * len(self.poles)
        self._docs: Optional[_Node] = None
        self._terms: Optional[_Node] = None
        self._total = 0
        self._n = 0
        self._nd = 0
        self._bt = _number(bm25_ood_threshold)
        self._dt = _number(dense_ood_threshold)
        self.cstar = CStarTwoPhaseSemilattice() if cstar is None else cstar
        self._lock = threading.RLock()
        self._rev = self.cstar.revision
        self._bad = False

    def _check(self) -> None:
        if self._bad or self._rev != self.cstar.revision:
            raise RuntimeError(
                "unpublished C* change or incomplete commit, reconcile before serving"
            )

    def _prepare(self, doc: _Doc, insert: bool) -> Tuple[Any, ...]:
        sid = doc.sid
        key = _key(sid)
        docs = _put(self._docs, key, doc if insert else None)
        terms = self._terms
        for term, f in doc.tf.items():
            k = _key(term)
            roots = list(_get(terms, k) or (None, None, None))
            pk = doc.length.to_bytes(8, "big") + key
            roots[f - 1] = _edit(roots[f - 1], pk, _leaf(pk, doc, sid) if insert else None)
            terms = _put(terms, k, tuple(roots) if any(roots) else None)
        cell = None
        if doc.x is not None:
            p = doc.projection
            pk = (p + (1 << 63)).to_bytes(8, "big") + key
            item = _leaf(pk, doc, sid, p, dot_q15(doc.x, doc.x)) if insert else None
            cell = _edit(self._cells[doc.cell], pk, item)
        z = 1 if insert else -1
        return (
            docs,
            terms,
            cell,
            self._n + z,
            self._nd + z * int(doc.x is not None),
            self._total + z * doc.length,
        )

    def _publish(self, doc: _Doc, state: Tuple[Any, ...]) -> None:
        self._docs, self._terms, cell, self._n, self._nd, self._total = state
        if doc.x is not None:
            self._cells[doc.cell] = cell

    def enroll_fact(
        self,
        item_id: str,
        text: str,
        *,
        embedding: Optional[Any] = None,
        answer: Optional[str] = None,
        role_key: Optional[str] = None,
    ) -> bool:
        sid, text = _string(item_id), _string(text, True)
        role = "skill_role:" + sid if role_key is None else _string(role_key)
        answer = text if answer is None else _string(answer, True)
        toks = tokenize_exact_bm25(text)
        tf = {t: min(3, f) for t, f in Counter(toks).items()}
        x, j, p = None, -1, 0
        if embedding is not None:
            x = quantize_q15(embedding, self.dim)
            ps = np.einsum("ij,j->i", self.poles, x, dtype=np.int64, optimize=False)
            j = int(ps.argmax())
            p = int(ps[j])
        doc = _Doc(sid, role, text, answer, tf, len(toks), x, j, p)
        with self._lock, self.cstar._lock:
            self._check()
            if _get(self._docs, _key(sid)) is not None:
                return False
            state = self._prepare(doc, True)
            self._bad = True
            ok, _ = self.cstar.enroll(sid, role_key=role)
            if ok:
                self._publish(doc, state)
            self._rev = self.cstar.revision
            self._bad = False
            return ok

    def hot_excise(self, item_id: str) -> bool:
        sid = _string(item_id)
        with self._lock, self.cstar._lock:
            self._check()
            d = _get(self._docs, _key(sid))
            state = self._prepare(d, False) if d is not None else None
            self._bad = True
            self.cstar.excise(sid)
            if d is not None and state is not None:
                self._publish(d, state)
            self._rev = self.cstar.revision
            self._bad = False
            return d is not None

    def reconcile(self) -> None:
        """Exceptional barrier after an out-of-band C* audit join."""
        with self._lock, self.cstar._lock:
            if self._bad:
                raise RuntimeError("incomplete write, rebuild from authorized rows")
            self._bad = True
            for node in _walk(self._docs):
                d = node.value
                if not self.cstar.is_live(d.sid) or self.cstar.get_role_owner(d.role) != d.sid:
                    self._publish(d, self._prepare(d, False))
            self._rev = self.cstar.revision
            self._bad = False

    def _lexical(
        self, query: str, k: int, floor: float, stats: Dict[str, int], flat: bool
    ) -> List[Tuple[float, str]]:
        if not self._total:
            return []
        avg = self._total / self._n
        groups: List[Tuple[str, float, List[_Cursor]]] = []
        for term in sorted(set(tokenize_exact_bm25(query))):
            roots = _get(self._terms, _key(term))
            if roots is None:
                continue
            df = sum(t.size for t in roots if t is not None)
            idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
            groups.append(
                (term, idf, [_Cursor(t, i + 1) for i, t in enumerate(roots) if t is not None])
            )
        if not groups and floor >= 0:
            return []
        top: List[Tuple[float, str]] = []

        def score(d: _Doc) -> None:
            sc = 0.0
            for t, w, _ in groups:
                f = d.tf.get(t)
                if f:
                    sc += _bm(w, f, d.length, avg)
            stats["lex_scored"] += 1
            if sc > floor:
                _add_topk(top, k, sc, d.sid)

        if flat or floor < 0:
            for node in _walk(self._docs):
                score(node.value)
            return top

        seen: Set[str] = set()
        while True:
            upper = 0.0
            first: Optional[str] = None
            active: List[_Cursor] = []
            for _, w, curs in groups:
                u = 0.0
                for cur in curs:
                    if cur.stack:
                        active.append(cur)
                        u = max(u, _bm(w, cur.f, cur.stack[-1].value.length, avg))
                        m = min(node.first for node in cur.stack)
                        first = m if first is None else min(first, m)
                upper += u
            if not active or upper <= floor or (
                len(top) == k and first is not None and (-upper, first) >= top[-1]
            ):
                return top
            for cur in active:
                d = cur.pop()
                stats["pops"] += 1
                if d.sid not in seen:
                    seen.add(d.sid)
                    score(d)

    def _dense(
        self,
        q: np.ndarray,
        k: int,
        seeds: List[Tuple[float, str]],
        stats: Dict[str, int],
        flat: bool,
    ) -> List[Tuple[int, str]]:
        top: List[Tuple[int, str]] = []

        def score(d: _Doc) -> None:
            if d.x is not None:
                _add_topk(top, k, dot_q15(q, d.x), d.sid)
                stats["dots"] += 1

        if flat:
            for node in _walk(self._docs):
                if node.value.x is not None:
                    score(node.value)
            return top

        done: Set[str] = set()
        for _, sid in seeds:
            d = _get(self._docs, _key(sid))
            if d is not None and d.x is not None:
                score(d)
                done.add(sid)

        q2 = dot_q15(q, q)
        angles = np.einsum("ij,j->i", self.poles, q, dtype=np.int64, optimize=False)
        stats["poles"] = len(self.poles)

        def bound(i: int, t: _Node) -> Tuple[int, str, int, _Node]:
            stats["bounds"] += 1
            u = chord_bound(int(angles[i]), self._norms[i], q2, t.r2, t.lo, t.hi)
            return (-u, t.first, i, t)

        todo = [bound(i, t) for i, t in enumerate(self._cells) if t is not None]
        stats["seeds"] = len(done)
        stats["root_contenders"] = sum(
            t.size for u, m, _, t in todo if len(top) < k or (u, m) < top[-1]
        )
        if todo:
            j = min(range(len(todo)), key=lambda i: todo[i][:3])
            todo[-1], todo[j] = todo[j], todo[-1]
        while todo:
            neg, sid, i, t = todo.pop()
            if len(top) == k and (neg, sid) >= top[-1]:
                stats["skipped"] += t.size
                continue
            if t.bit < 0:
                if t.value.sid not in done:
                    score(t.value)
            else:
                a_node, b_node = bound(i, t.left), bound(i, t.right)
                todo.extend((a_node, b_node) if a_node[:2] > b_node[:2] else (b_node, a_node))
        return top

    def retrieve_dual_rrf(
        self,
        query: str,
        *,
        query_embedding: Optional[Any] = None,
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: float = 60.0,
        bm25_ood_threshold: Optional[float] = None,
        use_margin_ood_gate: bool = True,
        high_abs_thr: float = 0.56,
        min_tie_margin: float = 0.005,
        low_abs_thr: float = 0.35,
        strong_margin: float = 0.008,
        min_z_score: float = 3.0,
        require_structured_id_hit: bool = True,
    ) -> List[Tuple[str, float, str, str]]:
        return self.inspect_query(
            query,
            query_embedding=query_embedding,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            bm25_ood_threshold=bm25_ood_threshold,
            use_margin_ood_gate=use_margin_ood_gate,
            high_abs_thr=high_abs_thr,
            min_tie_margin=min_tie_margin,
            low_abs_thr=low_abs_thr,
            strong_margin=strong_margin,
            min_z_score=min_z_score,
            require_structured_id_hit=require_structured_id_hit,
        )[0]

    def inspect_query(
        self,
        query: str,
        *,
        query_embedding: Optional[Any] = None,
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: float = 60.0,
        bm25_ood_threshold: Optional[float] = None,
        use_margin_ood_gate: bool = True,
        high_abs_thr: float = 0.56,
        min_tie_margin: float = 0.005,
        low_abs_thr: float = 0.35,
        strong_margin: float = 0.008,
        min_z_score: float = 3.0,
        require_structured_id_hit: bool = True,
        flat: bool = False,
    ) -> Tuple[
        List[Tuple[str, float, str, str]],
        List[Tuple[float, str]],
        List[Tuple[int, str]],
        Dict[str, int],
    ]:
        _string(query, True)
        k = max(_nat(top_k), _nat(candidate_k))
        rk = _number(rrf_k)
        if rk < 0 or any(
            type(z) is not bool for z in (flat, require_structured_id_hit, use_margin_ood_gate)
        ):
            raise ValueError("invalid gate or RRF parameter")
        floor = self._bt if bm25_ood_threshold is None else _number(bm25_ood_threshold)
        hi, mt, lo, sm, zz = map(
            _number, (high_abs_thr, min_tie_margin, low_abs_thr, strong_margin, min_z_score)
        )
        stats: Dict[str, int] = dict(
            dots=0, bounds=0, skipped=0, poles=0, pops=0, lex_scored=0, mad_rows=0
        )
        with self._lock, self.cstar._lock:
            self._check()
            ids = extract_structured_ids(query) if require_structured_id_hit else []
            if not top_k or (ids and not any(_get(self._terms, _key(t)) for t in ids)):
                return [], [], [], stats
            b = self._lexical(query, k, floor, stats, flat)
            dense: List[Tuple[int, str]] = []
            if query_embedding is not None and self._nd:
                q = quantize_q15(query_embedding, self.dim)
                raw = self._dense(q, max(k, 2) if use_margin_ood_gate else k, b, stats, flat)
                good, dt = True, self._dt
                if use_margin_ood_gate:
                    dt = lo
                    a = -raw[0][0] / S2
                    gap = a + raw[1][0] / S2 if len(raw) >= 2 else a
                    good = a >= hi and gap >= mt
                    if not good and a >= lo and gap >= sm:
                        if self._nd < 4:
                            z = math.inf if a >= hi else 0.0
                        else:
                            vals = np.fromiter(
                                (
                                    dot_q15(q, t.value.x) / S2
                                    for t in _walk(self._docs)
                                    if t.value.x is not None
                                ),
                                dtype=np.float64,
                                count=self._nd,
                            )
                            stats["mad_rows"] = self._nd
                            med = float(np.median(vals))
                            mad = float(np.median(np.abs(vals - med)))
                            z = (a - med) / max(1.4826 * mad, 1e-6)
                        good = z >= zz
                if good:
                    dense = [(s, i) for s, i in raw[:k] if -s / S2 >= dt]
            ranks: Dict[str, float] = {}
            flags: Dict[str, int] = {}
            for bit, lane in ((1, b), (2, dense)):
                for rank, (_, sid) in enumerate(lane, 1):
                    ranks[sid] = ranks.get(sid, 0.0) + 1.0 / (rk + float(rank))
                    flags[sid] = flags.get(sid, 0) | bit
            ans = [
                (
                    sid,
                    ranks[sid],
                    _get(self._docs, _key(sid)).answer,
                    ("", "bm25", "dense", "dual_rrf")[flags[sid]],
                )
                for sid in sorted(ranks, key=lambda i: (-ranks[i], i))[:top_k]
            ]
            return ans, [(-s, i) for s, i in b], [(-s, i) for s, i in dense], stats

    def _frames(self) -> Iterator[bytes]:
        yield b"D01/chord/q15/1"
        yield struct.pack(">QQdd", self.dim, len(self.poles), self._bt, self._dt)
        yield self.poles.astype("<i2", copy=False).tobytes()
        yield struct.pack(">QQQ", self._n, self._nd, self._total)

        def tree(root: Optional[_Node], kind: str) -> Iterator[bytes]:
            yield struct.pack(">Q", 0 if root is None else root.size)
            for t in _walk(root, True):
                yield t.key
                yield struct.pack(">qqqQQ", t.bit, t.lo, t.hi, t.r2, t.size)
                yield t.first.encode()
                if t.bit >= 0:
                    continue
                if kind == "terms":
                    for u in t.value:
                        yield from tree(u, "post")
                elif kind == "docs":
                    d = t.value
                    for s in (d.sid, d.role, d.text, d.answer):
                        yield s.encode()
                    yield struct.pack(">QqqQ", d.length, d.cell, d.projection, len(d.tf))
                    for term, f in sorted(d.tf.items()):
                        yield term.encode()
                        yield bytes([f])
                    yield b"" if d.x is None else d.x.astype("<i2", copy=False).tobytes()
                else:
                    yield t.value.sid.encode()

        yield from tree(self._docs, "docs")
        yield from tree(self._terms, "terms")
        for x in self._cells:
            yield from tree(x, "dense")

    def canonical_digest(self) -> str:
        with self._lock, self.cstar._lock:
            self._check()
            h = hashlib.sha256()
            for x in self._frames():
                h.update(len(x).to_bytes(8, "big"))
                h.update(x)
            return h.hexdigest()


# ---------------------------------------------------------------------------
# D07 High-Throughput Fixed-Anchor Exact / ANN CHORD Index (100k-1M Ready)
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class _FixedAnchorItem:
    sid: str
    role: str
    x: np.ndarray  # read-only int16 (dim,)
    cell: int
    projection: int
    r2: int
    blk_projs: Optional[Tuple[int, ...]] = None
    blk_r2s: Optional[Tuple[int, ...]] = None
    tail_r2: int = 0


@dataclass(slots=True, frozen=True)
class _SlabBlock:
    start: int
    stop: int
    min_p: int
    max_p: int
    max_r2: int
    min_sid: str
    blk_min_p: Optional[Tuple[int, ...]] = None
    blk_max_p: Optional[Tuple[int, ...]] = None
    blk_max_r2: Optional[Tuple[int, ...]] = None
    head_lo: Optional[np.ndarray] = None
    head_hi: Optional[np.ndarray] = None
    max_tail_r2: int = 0


@dataclass(slots=True, frozen=True)
class _CellSlab:
    cell_id: int
    sids: Tuple[str, ...]
    vectors_i16: np.ndarray  # contiguous read-only int16 (n_j, dim)
    min_p: int
    max_p: int
    max_r2: int
    min_sid: str
    blocks: Tuple[_SlabBlock, ...]
    blk_min_p: Optional[Tuple[int, ...]] = None
    blk_max_p: Optional[Tuple[int, ...]] = None
    blk_max_r2: Optional[Tuple[int, ...]] = None
    head_lo: Optional[np.ndarray] = None
    head_hi: Optional[np.ndarray] = None
    max_tail_r2: int = 0
    head_f64: Optional[np.ndarray] = None
    tail_i16: Optional[np.ndarray] = None
    tail_r2: Optional[np.ndarray] = None
    sqrt_tail_r2: Optional[np.ndarray] = None
    hi8_i8: Optional[np.ndarray] = None
    hi8_shifts: Optional[np.ndarray] = None
    hi8_sq_h2: Optional[np.ndarray] = None
    hi8_sq_e2: Optional[np.ndarray] = None
    hi8_f32: Optional[np.ndarray] = None


def _merge_block_scores(
    top: List[Tuple[int, str]],
    limit: int,
    scores: np.ndarray,
    sids: Tuple[str, ...],
    offset: int,
) -> None:
    """Merge a block of exact int64 dot scores into canonical top-k list ``[(-score, sid)]``."""
    m = len(scores)
    if m == 0 or limit <= 0:
        return
    if len(top) == limit:
        tau = -top[-1][0]
        cand_idx = np.flatnonzero(scores >= tau)
        for idx in cand_idx.tolist():
            entry = (-int(scores[idx]), sids[offset + idx])
            if entry < top[-1]:
                bisect.insort(top, entry)
                top.pop()
        return

    if m > limit and m > 64:
        cut = int(np.partition(scores, m - limit)[m - limit])
        cand_idx = np.flatnonzero(scores >= cut)
        for idx in cand_idx.tolist():
            top.append((-int(scores[idx]), sids[offset + idx]))
    else:
        for idx in range(m):
            top.append((-int(scores[idx]), sids[offset + idx]))
    top.sort()
    if len(top) > limit:
        del top[limit:]


class FixedAnchorChordIndex:
    """High-throughput ``100k-1M``-ready immutable Epoch-0 CHORD partition index.

    Design invariants:
      - Immutable Epoch-0 pole matrix ``poles`` (never mutated by inserts or deletes),
        guaranteeing ``Hot == Cold`` (``DelSHA == 0``) across all ``k!`` enrollment
        permutations and arbitrary deletion histories in BOTH exact and ANN modes.
      - Unique deterministic pole assignment ``cell = argmax(poles @ x)`` (smallest index
        on ties) with exact Q15 projection ``p = poles[cell] @ x`` and ``r2 = x @ x``.
      - Lazy epoch-cached contiguous per-cell ``int16`` slabs canonically sorted by
        ``(projection, sid)`` and keyed on ``cstar.revision``, with sub-block CHORD
        summaries for tight pruning.
      - Exact mode (``exact=True``): exact Cauchy-Schwarz cell + sub-block pruning with
        exact ``sid`` tie-breaking and 0-ULP bit-exact ``binary64`` DGEMV scoring
        (``d <= 65536`` -> ``65536 * 32767^2 = 7.03e13 < 2^53 = 9.00e15``).
      - Fixed-Anchor ANN mode (``exact=False, n_probe=P``): probes strictly the top-``P``
        cells ranked by ``(-chord_bound, pole_index)``, preserving 100% ``Hot == Cold``.
    """

    def __init__(
        self,
        dim: int,
        *,
        poles: Optional[Any] = None,
        n_poles: int = 64,
        seed: int = 0,
        poles_prequantized: bool = False,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        block_size: int = DEFAULT_SLAB_BLOCK_SIZE,
        basis: Optional[Any] = None,
        n_blocks: int = 1,
        prefix_dim: Optional[int] = None,
        use_hi8_filter: bool = False,
        use_native_c99: Optional[bool] = None,
    ) -> None:
        if type(dim) is not int or not 1 <= dim <= MAX_DIM:
            raise ValueError("dim must be int in [1, 65536]")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be positive int")
        if type(poles_prequantized) is not bool:
            raise ValueError("poles_prequantized must be bool")
        if type(use_hi8_filter) is not bool:
            raise ValueError("use_hi8_filter must be bool")
        if use_native_c99 is not None and type(use_native_c99) is not bool:
            raise ValueError("use_native_c99 must be bool or None")
        if prefix_dim is not None and (type(prefix_dim) is not int or not 1 <= prefix_dim < dim):
            raise ValueError(f"prefix_dim must be int in [1, {dim - 1}] or None")

        self.dim = dim
        self._block_size = block_size
        self._n_blocks = n_blocks
        self._block_slices: Tuple[Tuple[int, int], ...] = _make_block_slices(dim, n_blocks)
        self._prefix_dim: Optional[int] = prefix_dim
        self._use_hi8_filter: bool = use_hi8_filter
        self._native_lib: Optional[ctypes.CDLL] = (
            load_native_chord_lib()
            if (use_hi8_filter and use_native_c99 is not False)
            else None
        )

        if basis is not None:
            b_arr = np.asarray(basis, dtype=np.float64)
            if b_arr.ndim != 2 or b_arr.shape != (dim, dim) or not np.isfinite(b_arr).all():
                raise ValueError(f"basis must be a finite 2D array of shape ({dim}, {dim})")
            b_clean = np.array(b_arr, dtype=np.float64, order="C", copy=True)
            b_clean[b_clean == 0.0] = 0.0
            b_clean.setflags(write=False)
            self._basis_f64: Optional[np.ndarray] = b_clean
            b_t = np.ascontiguousarray(b_clean.T, dtype=np.float64)
            b_t.setflags(write=False)
            self._basis_t_f64: Optional[np.ndarray] = b_t
            b_abs_t = np.ascontiguousarray(np.abs(b_t), dtype=np.float64)
            b_abs_t.setflags(write=False)
            self._abs_basis_t_f64: Optional[np.ndarray] = b_abs_t
        else:
            self._basis_f64 = None
            self._basis_t_f64 = None
            self._abs_basis_t_f64 = None

        if poles is None:
            q_poles = make_epoch0_poles(dim, n_poles, seed=seed)
        elif poles_prequantized:
            arr = np.asarray(poles)
            if (
                arr.ndim != 2
                or arr.shape[0] < 1
                or arr.shape[1] != dim
                or arr.dtype != np.int16
                or int(arr.min()) < -S
                or int(arr.max()) > S
                or not bool(np.any(arr, axis=1).all())
            ):
                raise ValueError("poles_prequantized requires nonzero int16 Q15 matrix (M, dim)")
            q_poles = np.array(arr, dtype=np.int16, order="C", copy=True)
            q_poles.setflags(write=False)
        else:
            pole_arr = np.asarray(poles)
            if pole_arr.ndim == 2:
                if pole_arr.shape[0] < 1 or pole_arr.shape[1] != dim:
                    raise ValueError("poles must have shape (M, dim) with M >= 1")
                q_poles = _quantize_q15_batch(pole_arr, dim)
            else:
                rows = [quantize_q15(p, dim) for p in poles]
                if not rows:
                    raise ValueError("at least one pole is required")
                q_poles = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.int16)
                q_poles.setflags(write=False)

        self.poles: np.ndarray = q_poles
        self._poles_f64: np.ndarray = np.ascontiguousarray(self.poles, dtype=np.float64)
        self._poles_f64.setflags(write=False)
        self._pole_norms: Tuple[int, ...] = tuple(
            dot_q15(self.poles[j], self.poles[j]) for j in range(len(self.poles))
        )
        if n_blocks > 1:
            self._pole_blk_norms: Optional[Tuple[Tuple[int, ...], ...]] = tuple(
                tuple(
                    dot_q15(self.poles[j, lo:hi], self.poles[j, lo:hi])
                    for lo, hi in self._block_slices
                )
                for j in range(len(self.poles))
            )
            self._poles_blk_f64: Optional[Tuple[np.ndarray, ...]] = tuple(
                np.ascontiguousarray(self._poles_f64[:, lo:hi], dtype=np.float64)
                for lo, hi in self._block_slices
            )
        else:
            self._pole_blk_norms = None
            self._poles_blk_f64 = None
        self.cstar: CStarTwoPhaseSemilattice = (
            CStarTwoPhaseSemilattice() if cstar is None else cstar
        )
        self._lock = threading.RLock()
        self._items: Dict[str, _FixedAnchorItem] = {}
        self._role_to_sid: Dict[str, str] = {}
        self._cell_sids: List[Set[str]] = [set() for _ in range(len(self.poles))]
        self._slabs: List[Optional[_CellSlab]] = [None] * len(self.poles)
        self._cell_dirty: List[bool] = [False] * len(self.poles)
        self._synced_cstar_rev: int = self.cstar.revision
        self._slab_cache_rev: int = -1
        self._mut_epoch: int = 0
        self._slab_cache_epoch: int = -1
        self._basis_exact_int: Optional[List[List[int]]] = None

    @property
    def n_poles(self) -> int:
        return len(self.poles)

    @property
    def n_blocks(self) -> int:
        return self._n_blocks

    @property
    def prefix_dim(self) -> Optional[int]:
        return self._prefix_dim

    def _get_basis_exact_ints(self) -> List[List[int]]:
        """Lazily convert ``self._basis_t_f64`` to exact common-denominator dyadic integers."""
        if self._basis_exact_int is None:
            assert_basis = self._basis_t_f64
            if assert_basis is None:
                return []
            d = self.dim
            ratios = [[float(assert_basis[r, c]).as_integer_ratio() for c in range(d)] for r in range(d)]
            max_den = max(den for row in ratios for _, den in row)
            self._basis_exact_int = [
                [num * (max_den // den) for num, den in row]
                for row in ratios
            ]
        return self._basis_exact_int

    def _quantize_transformed_exact_bigint(self, vec_1d: np.ndarray) -> np.ndarray:
        """Exact arbitrary-precision dyadic basis product + Q15 midpoint ties-to-even rounding (`W1-10-S01-F01`)."""
        d = self.dim
        if vec_1d.dtype.kind == "f":
            if not np.isfinite(vec_1d).all():
                raise ValueError("nonfinite vector")
            ratios = [float(x).as_integer_ratio() for x in vec_1d]
            den = max(t for _, t in ratios)
            vx = [m * (den // t) for m, t in ratios]
        else:
            vx = [int(x) for x in vec_1d]
        b_ints = self._get_basis_exact_ints()
        ys = [0] * d
        for k in range(d):
            vk = vx[k]
            if vk == 0:
                continue
            row_b = b_ints[k]
            for j in range(d):
                ys[j] += vk * row_b[j]
        norm2 = sum(y * y for y in ys)
        if not norm2:
            raise ValueError("zero vector")
        out: List[int] = []
        for y in ys:
            n = S2 * y * y
            u = math.isqrt(n // norm2)
            gap = 4 * n - (2 * u + 1) ** 2 * norm2
            u += int(gap > 0 or (gap == 0 and u % 2 == 1))
            out.append(-u if y < 0 else u)
        res = np.array(out, dtype=np.int16)
        res.setflags(write=False)
        return res

    def _quantize_single_with_basis(self, vec: Any) -> np.ndarray:
        """Batch-size-invariant Q15 quantization with basis transform (`W1-10-S01-F01`)."""
        if self._basis_t_f64 is None:
            return quantize_q15(vec, self.dim)
        raw_in = np.asarray(vec)
        if raw_in.dtype.kind not in "fiu" or raw_in.dtype.itemsize > 8 or raw_in.size != self.dim:
            raise ValueError("invalid embedding")
        raw_in = raw_in.reshape(-1)
        if raw_in.dtype.kind == "f" and not np.isfinite(raw_in).all():
            raise ValueError("invalid embedding")
        if not np.any(raw_in):
            raise ValueError("zero vector")
        if raw_in.dtype in _FAST_QUANT_DTYPES and self._abs_basis_t_f64 is not None:
            af = raw_in.astype(np.float64, copy=False)
            abs_af = np.abs(af)
            in_max = float(abs_af.max())
            if 1e-100 <= in_max <= 1e100:
                t_vec = af @ self._basis_t_f64
                abs_dot = abs_af @ self._abs_basis_t_f64
                if np.isfinite(t_vec).all() and np.isfinite(abs_dot).all():
                    abs_t = np.abs(t_vec)
                    max_abs = float(abs_t.max())
                    if 1e-100 <= max_abs <= 1e100 and max_abs >= in_max * 1e-6:
                        _, exp = math.frexp(max_abs)
                        scaled = np.ldexp(t_vec, -exp)
                        norm2_f = float(np.dot(scaled, scaled))
                        if norm2_f > 0.0 and math.isfinite(norm2_f):
                            norm_f = math.sqrt(norm2_f)
                            # Higham forward-error bound on DGEMV/DGEMM dot-product cancellation (`W2-09-S04-F02`)
                            gamma_d = 4.0 * float(max(1, self.dim)) * 2.220446049250313e-16
                            err_scaled = np.ldexp(abs_dot * gamma_d, -exp)
                            err_norm = float(math.sqrt(float(np.dot(err_scaled, err_scaled))))
                            if math.isfinite(err_norm) and err_norm < 0.01 * norm_f:
                                inv_norm = float(S) / norm_f
                                y = inv_norm * scaled
                                abs_y = np.abs(y)
                                rounded_abs = np.rint(abs_y)
                                err_y = (
                                    2.0
                                    * inv_norm
                                    * (err_scaled + (np.abs(scaled) * (err_norm / norm_f)))
                                    + 1e-4
                                )
                                if (
                                    float((np.abs(abs_y - rounded_abs) + err_y).max()) <= 0.4995
                                    and float(rounded_abs.max()) <= float(S)
                                ):
                                    res = np.copysign(rounded_abs, t_vec).astype(np.int16)
                                    res.setflags(write=False)
                                    return res
        return self._quantize_transformed_exact_bigint(raw_in)

    def _quantize_batch_with_basis(self, vecs: Any) -> np.ndarray:
        """Batch-size-invariant Q15 quantization with basis transform (`W1-10-S01-F01`, `W2-09-S04-F02`)."""
        if self._basis_t_f64 is None:
            return _quantize_q15_batch(np.asarray(vecs), self.dim)
        arr = np.asarray(vecs)
        if arr.ndim != 2 or arr.shape[1] != self.dim or arr.dtype.kind not in "fiu" or arr.dtype.itemsize > 8:
            raise ValueError("invalid batch embeddings")
        n = arr.shape[0]
        if n == 0:
            out_empty = np.empty((0, self.dim), dtype=np.int16)
            out_empty.setflags(write=False)
            return out_empty
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValueError("invalid batch embeddings")
        out = np.empty((n, self.dim), dtype=np.int16)
        if arr.dtype not in _FAST_QUANT_DTYPES or self._abs_basis_t_f64 is None:
            for i in range(n):
                out[i] = self._quantize_transformed_exact_bigint(arr[i])
            out.setflags(write=False)
            return out
        af = arr.astype(np.float64, copy=False)
        abs_af = np.abs(af)
        in_max = abs_af.max(axis=1)
        if bool(np.any(in_max == 0.0)):
            raise ValueError("zero vector")
        t_mat = af @ self._basis_t_f64
        abs_dot_mat = abs_af @ self._abs_basis_t_f64
        finite_row = np.all(np.isfinite(t_mat), axis=1) & np.all(np.isfinite(abs_dot_mat), axis=1)
        abs_t = np.abs(t_mat)
        max_abs = np.where(finite_row, abs_t.max(axis=1), 0.0)
        well_scaled = (
            finite_row
            & (in_max >= 1e-100)
            & (in_max <= 1e100)
            & (max_abs >= 1e-100)
            & (max_abs <= 1e100)
            & (max_abs >= in_max * 1e-6)
        )
        fast_idx = np.flatnonzero(well_scaled)
        fallback_idx = list(np.flatnonzero(~well_scaled).tolist())
        if fast_idx.size > 0:
            sub = t_mat[fast_idx]
            sub_abs_dot = abs_dot_mat[fast_idx]
            _, exps = np.frexp(max_abs[fast_idx])
            scaled = np.ldexp(sub, -exps[:, None])
            norm2 = np.einsum("ij,ij->i", scaled, scaled)
            norm = np.sqrt(norm2)
            gamma_d = 4.0 * float(max(1, self.dim)) * 2.220446049250313e-16
            err_scaled = np.ldexp(sub_abs_dot * gamma_d, -exps[:, None])
            err_norm = np.sqrt(np.einsum("ij,ij->i", err_scaled, err_scaled))
            inv_norm = float(S) / norm
            y = scaled * inv_norm[:, None]
            abs_y = np.abs(y)
            rounded_abs = np.rint(abs_y)
            err_y = (
                2.0
                * inv_norm[:, None]
                * (err_scaled + np.abs(scaled) * (err_norm / norm)[:, None])
                + 1e-4
            )
            safe = (
                np.isfinite(err_norm)
                & (err_norm < 0.01 * norm)
                & ((np.abs(abs_y - rounded_abs) + err_y).max(axis=1) <= 0.4995)
                & (rounded_abs.max(axis=1) <= float(S))
            )
            ok_pos = np.flatnonzero(safe)
            if ok_pos.size > 0:
                out[fast_idx[ok_pos]] = np.copysign(rounded_abs[ok_pos], sub[ok_pos]).astype(np.int16)
            bad_pos = np.flatnonzero(~safe)
            if bad_pos.size > 0:
                fallback_idx.extend(fast_idx[bad_pos].tolist())
        for i in fallback_idx:
            out[i] = self._quantize_transformed_exact_bigint(arr[i])
        out.setflags(write=False)
        return out

    def _transform_single(self, vec: Any) -> Any:
        if self._basis_t_f64 is None:
            return vec
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if arr.size != self.dim or not np.isfinite(arr).all():
            raise ValueError("invalid embedding")
        return arr @ self._basis_t_f64

    def _transform_batch(self, vecs: np.ndarray) -> np.ndarray:
        if self._basis_t_f64 is None:
            return vecs
        arr = np.asarray(vecs, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim or not np.isfinite(arr).all():
            raise ValueError("invalid batch embeddings")
        return arr @ self._basis_t_f64

    def __len__(self) -> int:
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            return len(self._items)

    def _sync_cstar_locked(self) -> None:
        cur_rev = self.cstar.revision
        if cur_rev == self._synced_cstar_rev:
            return
        rev, live_ids, live_roles = self.cstar.snapshot_live_roles()
        tomb_roles = frozenset(self.cstar.tombstoned_roles)
        stale: List[str] = []
        for sid, item in self._items.items():
            if (
                sid not in live_ids
                or item.role in tomb_roles
                or (sid in live_roles and live_roles[sid] != item.role)
            ):
                stale.append(sid)
        if stale:
            for sid in stale:
                item = self._items.pop(sid)
                if self._role_to_sid.get(item.role) == sid:
                    del self._role_to_sid[item.role]
                self._cell_sids[item.cell].discard(sid)
                self._cell_dirty[item.cell] = True
            self._mut_epoch += 1
        self._synced_cstar_rev = rev

    def _rebuild_cell_slab_locked(self, cell_id: int) -> None:
        sids_set = self._cell_sids[cell_id]
        if not sids_set:
            self._slabs[cell_id] = None
            self._cell_dirty[cell_id] = False
            return
        ordered = sorted(
            (self._items[s] for s in sids_set),
            key=lambda it: (it.projection, it.sid),
        )
        n = len(ordered)
        sids = tuple(it.sid for it in ordered)
        vecs = np.ascontiguousarray(np.stack([it.x for it in ordered], axis=0), dtype=np.int16)
        vecs.setflags(write=False)
        min_p = ordered[0].projection
        max_p = ordered[-1].projection
        max_r2 = max(it.r2 for it in ordered)
        min_sid = min(sids)

        use_blk = self._n_blocks > 1
        pdim = self._prefix_dim
        if use_blk:
            cell_blk_min_p: Optional[Tuple[int, ...]] = tuple(
                min(it.blk_projs[b] for it in ordered)  # type: ignore[index]
                for b in range(self._n_blocks)
            )
            cell_blk_max_p: Optional[Tuple[int, ...]] = tuple(
                max(it.blk_projs[b] for it in ordered)  # type: ignore[index]
                for b in range(self._n_blocks)
            )
            cell_blk_max_r2: Optional[Tuple[int, ...]] = tuple(
                max(it.blk_r2s[b] for it in ordered)  # type: ignore[index]
                for b in range(self._n_blocks)
            )
        else:
            cell_blk_min_p = None
            cell_blk_max_p = None
            cell_blk_max_r2 = None

        if pdim is not None:
            head_i16 = vecs[:, :pdim]
            head_f64: Optional[np.ndarray] = np.ascontiguousarray(head_i16, dtype=np.float64)
            head_f64.setflags(write=False)
            tail_i16: Optional[np.ndarray] = np.ascontiguousarray(vecs[:, pdim:], dtype=np.int16)
            tail_i16.setflags(write=False)
            tail_r2_arr = np.array([it.tail_r2 for it in ordered], dtype=np.int64)
            tail_r2_arr.setflags(write=False)
            sqrt_tail_arr = np.sqrt(tail_r2_arr.astype(np.float64))
            sqrt_tail_arr.setflags(write=False)
            cell_head_lo: Optional[np.ndarray] = head_i16.min(axis=0).astype(np.int64)
            cell_head_hi: Optional[np.ndarray] = head_i16.max(axis=0).astype(np.int64)
            cell_head_lo.setflags(write=False)
            cell_head_hi.setflags(write=False)
            cell_max_tail_r2 = int(tail_r2_arr.max())
        else:
            head_f64 = None
            tail_i16 = None
            tail_r2_arr = None
            sqrt_tail_arr = None
            cell_head_lo = None
            cell_head_hi = None
            cell_max_tail_r2 = 0

        if self._use_hi8_filter:
            h8, hi8_shifts, hi8_sq_h2, hi8_sq_e2 = _pack_hi8_adaptive_per_row(vecs, self._native_lib)
            h8.setflags(write=False)
            hi8_shifts.setflags(write=False)
            hi8_sq_h2.setflags(write=False)
            hi8_sq_e2.setflags(write=False)
            if self._native_lib is None and self.dim <= 1024:
                hi8_f32: Optional[np.ndarray] = np.ascontiguousarray(h8, dtype=np.float32)
                hi8_f32.setflags(write=False)
            else:
                hi8_f32 = None
            hi8_i8: Optional[np.ndarray] = h8
            hi8_sh_opt: Optional[np.ndarray] = hi8_shifts
            hi8_h2_opt: Optional[np.ndarray] = hi8_sq_h2
            hi8_e2_opt: Optional[np.ndarray] = hi8_sq_e2
        else:
            hi8_i8 = None
            hi8_sh_opt = None
            hi8_h2_opt = None
            hi8_e2_opt = None
            hi8_f32 = None

        bsz = self._block_size
        blocks: List[_SlabBlock] = []
        for start in range(0, n, bsz):
            stop = min(n, start + bsz)
            if use_blk:
                b_min_p: Optional[Tuple[int, ...]] = tuple(
                    min(ordered[idx].blk_projs[b] for idx in range(start, stop))  # type: ignore[index]
                    for b in range(self._n_blocks)
                )
                b_max_p: Optional[Tuple[int, ...]] = tuple(
                    max(ordered[idx].blk_projs[b] for idx in range(start, stop))  # type: ignore[index]
                    for b in range(self._n_blocks)
                )
                b_max_r2: Optional[Tuple[int, ...]] = tuple(
                    max(ordered[idx].blk_r2s[b] for idx in range(start, stop))  # type: ignore[index]
                    for b in range(self._n_blocks)
                )
            else:
                b_min_p = None
                b_max_p = None
                b_max_r2 = None
            if pdim is not None and tail_r2_arr is not None:
                bh_lo: Optional[np.ndarray] = vecs[start:stop, :pdim].min(axis=0).astype(np.int64)
                bh_hi: Optional[np.ndarray] = vecs[start:stop, :pdim].max(axis=0).astype(np.int64)
                bh_lo.setflags(write=False)
                bh_hi.setflags(write=False)
                b_max_tr2 = int(tail_r2_arr[start:stop].max())
            else:
                bh_lo = None
                bh_hi = None
                b_max_tr2 = 0
            blocks.append(
                _SlabBlock(
                    start=start,
                    stop=stop,
                    min_p=ordered[start].projection,
                    max_p=ordered[stop - 1].projection,
                    max_r2=max(ordered[idx].r2 for idx in range(start, stop)),
                    min_sid=min(sids[start:stop]),
                    blk_min_p=b_min_p,
                    blk_max_p=b_max_p,
                    blk_max_r2=b_max_r2,
                    head_lo=bh_lo,
                    head_hi=bh_hi,
                    max_tail_r2=b_max_tr2,
                )
            )
        self._slabs[cell_id] = _CellSlab(
            cell_id=cell_id,
            sids=sids,
            vectors_i16=vecs,
            min_p=min_p,
            max_p=max_p,
            max_r2=max_r2,
            min_sid=min_sid,
            blocks=tuple(blocks),
            blk_min_p=cell_blk_min_p,
            blk_max_p=cell_blk_max_p,
            blk_max_r2=cell_blk_max_r2,
            head_lo=cell_head_lo,
            head_hi=cell_head_hi,
            max_tail_r2=cell_max_tail_r2,
            head_f64=head_f64,
            tail_i16=tail_i16,
            tail_r2=tail_r2_arr,
            sqrt_tail_r2=sqrt_tail_arr,
            hi8_i8=hi8_i8,
            hi8_shifts=hi8_sh_opt,
            hi8_sq_h2=hi8_h2_opt,
            hi8_sq_e2=hi8_e2_opt,
            hi8_f32=hi8_f32,
        )
        self._cell_dirty[cell_id] = False

    def _ensure_slabs_locked(self) -> Tuple[_CellSlab, ...]:
        cur_rev = self.cstar.revision
        if self._slab_cache_rev != cur_rev or self._slab_cache_epoch != self._mut_epoch:
            for j, dirty in enumerate(self._cell_dirty):
                if dirty:
                    self._rebuild_cell_slab_locked(j)
            self._slab_cache_rev = cur_rev
            self._slab_cache_epoch = self._mut_epoch
        return tuple(slab for slab in self._slabs if slab is not None)

    def enroll(
        self,
        sid: str,
        vec: Any,
        *,
        role_key: Optional[str] = None,
    ) -> bool:
        """Deterministically quantize ``vec`` to Q15 and enroll ``sid`` into its Epoch-0 cell."""
        key_sid = _string(sid)
        role = f"skill_role:{key_sid}" if role_key is None else _string(role_key)
        x = self._quantize_single_with_basis(vec)
        x_f64 = x.astype(np.float64)
        ps = np.rint(self._poles_f64 @ x_f64).astype(np.int64)
        cell = int(np.argmax(ps))
        proj = int(ps[cell])
        r2 = dot_q15(x, x)
        if self._n_blocks > 1:
            pole_c = self.poles[cell]
            blk_projs: Optional[Tuple[int, ...]] = tuple(
                dot_q15(pole_c[lo:hi], x[lo:hi]) for lo, hi in self._block_slices
            )
            blk_r2s: Optional[Tuple[int, ...]] = tuple(
                dot_q15(x[lo:hi], x[lo:hi]) for lo, hi in self._block_slices
            )
        else:
            blk_projs = None
            blk_r2s = None
        tail_r2 = dot_q15(x[self._prefix_dim :], x[self._prefix_dim :]) if self._prefix_dim is not None else 0
        item = _FixedAnchorItem(
            sid=key_sid,
            role=role,
            x=x,
            cell=cell,
            projection=proj,
            r2=r2,
            blk_projs=blk_projs,
            blk_r2s=blk_r2s,
            tail_r2=tail_r2,
        )
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            if key_sid in self._items or role in self._role_to_sid:
                return False
            ok, _ = self.cstar.enroll(key_sid, role_key=role)
            if not ok:
                return False
            self._items[key_sid] = item
            self._role_to_sid[role] = key_sid
            self._cell_sids[cell].add(key_sid)
            self._cell_dirty[cell] = True
            self._mut_epoch += 1
            self._synced_cstar_rev = self.cstar.revision
            return True

    def enroll_batch(
        self,
        sids: Sequence[str],
        vectors: Any,
        *,
        role_keys: Optional[Sequence[Optional[str]]] = None,
    ) -> List[bool]:
        """Batch-enroll ``(sids, vectors)`` with vectorized exact Q15 quantization & pole routing.

        Produces bit-identical index state and canonical digest to sequential ``enroll()``.
        """
        n = len(sids)
        if role_keys is not None and len(role_keys) != n:
            raise ValueError("role_keys length must match sids length")
        clean_sids = [_string(s) for s in sids]
        clean_roles = [
            f"skill_role:{clean_sids[i]}"
            if role_keys is None or role_keys[i] is None
            else _string(role_keys[i])
            for i in range(n)
        ]
        if n == 0:
            return []

        q_mat = self._quantize_batch_with_basis(vectors)
        if q_mat.shape[0] != n:
            raise ValueError("vectors row count must match sids length")

        cells = np.empty(n, dtype=np.int64)
        projs = np.empty(n, dtype=np.int64)
        r2s = np.empty(n, dtype=np.int64)
        use_blk = self._n_blocks > 1
        pdim = self._prefix_dim
        blk_projs_arr = np.empty((n, self._n_blocks), dtype=np.int64) if use_blk else None
        blk_r2s_arr = np.empty((n, self._n_blocks), dtype=np.int64) if use_blk else None
        tail_r2s_arr = np.empty(n, dtype=np.int64) if pdim is not None else None

        chunk = 4096
        poles_t = self._poles_f64.T
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            xf = q_mat[start:stop].astype(np.float64)
            ps = np.rint(xf @ poles_t).astype(np.int64)
            c_idx = np.argmax(ps, axis=1)
            cells[start:stop] = c_idx
            projs[start:stop] = ps[np.arange(stop - start), c_idx]
            r2s[start:stop] = np.rint(np.einsum("ij,ij->i", xf, xf)).astype(np.int64)
            if use_blk and blk_projs_arr is not None and blk_r2s_arr is not None:
                pc_f64 = self._poles_f64[c_idx]
                for b, (lo, hi) in enumerate(self._block_slices):
                    xb = xf[:, lo:hi]
                    blk_projs_arr[start:stop, b] = np.rint(
                        np.einsum("ij,ij->i", xb, pc_f64[:, lo:hi])
                    ).astype(np.int64)
                    blk_r2s_arr[start:stop, b] = np.rint(
                        np.einsum("ij,ij->i", xb, xb)
                    ).astype(np.int64)
            if pdim is not None and tail_r2s_arr is not None:
                xt = xf[:, pdim:]
                tail_r2s_arr[start:stop] = np.rint(np.einsum("ij,ij->i", xt, xt)).astype(np.int64)

        results: List[bool] = []
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            any_added = False
            for i in range(n):
                sid = clean_sids[i]
                role = clean_roles[i]
                if sid in self._items or role in self._role_to_sid:
                    results.append(False)
                    continue
                ok, _ = self.cstar.enroll(sid, role_key=role)
                if not ok:
                    results.append(False)
                    continue
                row_x = q_mat[i].copy()
                row_x.setflags(write=False)
                cell = int(cells[i])
                bp = (
                    tuple(int(v) for v in blk_projs_arr[i].tolist())
                    if blk_projs_arr is not None
                    else None
                )
                br = (
                    tuple(int(v) for v in blk_r2s_arr[i].tolist())
                    if blk_r2s_arr is not None
                    else None
                )
                tr2 = int(tail_r2s_arr[i]) if tail_r2s_arr is not None else 0
                self._items[sid] = _FixedAnchorItem(
                    sid=sid,
                    role=role,
                    x=row_x,
                    cell=cell,
                    projection=int(projs[i]),
                    r2=int(r2s[i]),
                    blk_projs=bp,
                    blk_r2s=br,
                    tail_r2=tr2,
                )
                self._role_to_sid[role] = sid
                self._cell_sids[cell].add(sid)
                self._cell_dirty[cell] = True
                any_added = True
                results.append(True)
            if any_added:
                self._mut_epoch += 1
            self._synced_cstar_rev = self.cstar.revision
        return results

    def hot_excise(self, sid: str) -> bool:
        """Exact sticky unlearning of ``sid`` from C* and its immutable Epoch-0 cell."""
        key_sid = _string(sid)
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            item = self._items.pop(key_sid, None)
            self.cstar.excise(key_sid)
            if item is not None:
                if self._role_to_sid.get(item.role) == key_sid:
                    del self._role_to_sid[item.role]
                self._cell_sids[item.cell].discard(key_sid)
                self._cell_dirty[item.cell] = True
                self._mut_epoch += 1
            self._synced_cstar_rev = self.cstar.revision
            return item is not None

    def reconcile(self) -> None:
        """Explicitly synchronize against any out-of-band C* audit updates."""
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()

    def retrieve(
        self,
        query: Any,
        top_k: int = 10,
        exact: bool = True,
        n_probe: Optional[int] = None,
    ) -> List[Tuple[str, int]]:
        """Retrieve ``top_k`` ``(sid, exact_q15_dot_int64)`` pairs sorted by ``(-score, sid)``.

        - ``exact=True`` (default): 100% exact recall via integer Cauchy-Schwarz cell and
          sub-block pruning plus 0-ULP bit-exact ``binary64`` DGEMV.
        - ``exact=False, n_probe=P``: probes strictly the top-``P`` cells ranked by
          ``(-chord_bound, pole_index)``, maintaining exact ``Hot == Cold`` (``DelSHA == 0``).
        """
        hits, _ = self.retrieve_with_stats(query, top_k=top_k, exact=exact, n_probe=n_probe)
        return hits

    def retrieve_with_stats(
        self,
        query: Any,
        *,
        top_k: int = 10,
        exact: bool = True,
        n_probe: Optional[int] = None,
    ) -> Tuple[List[Tuple[str, int]], Dict[str, Any]]:
        """Retrieve top-k results alongside exact cell/block/sub-vector pruning telemetry."""
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be non-negative int")
        if type(exact) is not bool:
            raise ValueError("exact must be bool")
        if n_probe is not None and (type(n_probe) is not int or n_probe < 1):
            raise ValueError("n_probe must be positive int or None")

        q = self._quantize_single_with_basis(query)
        q_f64 = q.astype(np.float64)
        q2 = dot_q15(q, q)
        angles = np.rint(self._poles_f64 @ q_f64).astype(np.int64)

        use_blk = self._n_blocks > 1 and self._pole_blk_norms is not None and self._poles_blk_f64 is not None
        if use_blk and self._poles_blk_f64 is not None:
            q_blk_q2s: Tuple[int, ...] = tuple(
                dot_q15(q[lo:hi], q[lo:hi]) for lo, hi in self._block_slices
            )
            q_blk_angles: Tuple[np.ndarray, ...] = tuple(
                np.rint(self._poles_blk_f64[b] @ q_f64[lo:hi]).astype(np.int64)
                for b, (lo, hi) in enumerate(self._block_slices)
            )
        else:
            q_blk_q2s = ()
            q_blk_angles = ()

        pdim = self._prefix_dim
        if pdim is not None:
            q_head_i64 = q[:pdim].astype(np.int64)
            q_head_f64 = q_f64[:pdim]
            q_tail_f64 = q_f64[pdim:]
            q_tail_r2 = dot_q15(q[pdim:], q[pdim:])
            sqrt_q_tail_r2 = math.sqrt(float(q_tail_r2))
        else:
            q_head_i64 = None
            q_head_f64 = None
            q_tail_f64 = None
            q_tail_r2 = 0
            sqrt_q_tail_r2 = 0.0

        use_hi8 = self._use_hi8_filter and (self._native_lib is not None or self.dim <= 1024)
        if use_hi8:
            q_h8_arr, q_sh_arr, _, q_sq_e2_arr = _pack_hi8_adaptive_per_row(q[None, :], self._native_lib)
            q_hi8_shift = int(q_sh_arr[0])
            q_hi8_f32: Optional[np.ndarray] = (
                q_h8_arr[0].astype(np.float32) if self._native_lib is None else None
            )
            q_sq_eq = int(q_sq_e2_arr[0])
            q_sq_q2 = _isqrt_ceil_u64(q2)
        else:
            q_hi8_shift = 8
            q_hi8_f32 = None
            q_sq_eq = 0
            q_sq_q2 = 0

        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            active_slabs = self._ensure_slabs_locked()
            n_live = len(self._items)

        stats: Dict[str, Any] = {
            "mode": "exact" if exact else "fixed_anchor_ann",
            "n_live": n_live,
            "cells_total": len(self.poles),
            "cells_nonempty": len(active_slabs),
            "cells_probed": 0,
            "cells_pruned": 0,
            "blocks_probed": 0,
            "blocks_pruned": 0,
            "dots_computed": 0,
            "prefix_dots_computed": 0,
            "hi8_dots_computed": 0,
            "vectors_pruned_subvec": 0,
            "effective_dim_ops_pct": 0.0,
        }
        if top_k == 0 or not active_slabs:
            return [], stats

        top: List[Tuple[int, str]] = []
        norms = self._pole_norms
        pole_blk_norms = self._pole_blk_norms

        def _exact_upper_bound(
            cid: int,
            min_p: int,
            max_p: int,
            max_r2: int,
            b_min_p: Optional[Tuple[int, ...]],
            b_max_p: Optional[Tuple[int, ...]],
            b_max_r2: Optional[Tuple[int, ...]],
            h_lo: Optional[np.ndarray],
            h_hi: Optional[np.ndarray],
            max_tr2: int,
        ) -> int:
            u = chord_bound(int(angles[cid]), norms[cid], q2, max_r2, min_p, max_p)
            if use_blk and pole_blk_norms is not None and b_min_p is not None and b_max_p is not None and b_max_r2 is not None:
                c_angles = tuple(int(q_blk_angles[b][cid]) for b in range(self._n_blocks))
                u_blk = block_chord_bound(
                    c_angles, pole_blk_norms[cid], q_blk_q2s, b_max_r2, b_min_p, b_max_p
                )
                if u_blk < u:
                    u = u_blk
            if pdim is not None and q_head_i64 is not None and h_lo is not None and h_hi is not None:
                box_sum = int(np.maximum(q_head_i64 * h_lo, q_head_i64 * h_hi).sum())
                u_box = prefix_tail_bound(box_sum, q_tail_r2, max_tr2)
                if u_box < u:
                    u = u_box
            return u

        def _score_block(slab: _CellSlab, blk: _SlabBlock) -> None:
            start, stop = blk.start, blk.stop
            m = stop - start
            # Fast Path A: Exact Prefix-Tail Sub-Vector Pruning when top-k is populated & tail energy <= 25%
            if (
                pdim is not None
                and slab.head_f64 is not None
                and slab.tail_i16 is not None
                and slab.sqrt_tail_r2 is not None
                and q_head_f64 is not None
                and q_tail_f64 is not None
                and len(top) == top_k
                and (q_tail_r2 * 4 <= q2 and blk.max_tail_r2 * 4 <= blk.max_r2)
            ):
                tau = -top[-1][0]
                head_sc = np.rint(slab.head_f64[start:stop] @ q_head_f64).astype(np.int64)
                stats["prefix_dots_computed"] += m
                if q_tail_r2 == 0:
                    tail_slack = np.zeros(m, dtype=np.int64)
                else:
                    # +2 integer safety margin strictly exceeds 3-ULP binary64 sqrt rounding (< 0.03)
                    tail_slack = np.floor(sqrt_q_tail_r2 * slab.sqrt_tail_r2[start:stop]).astype(np.int64) + 2
                ub_vec = head_sc + tail_slack
                cand_local = np.flatnonzero(ub_vec >= tau)
                n_cand = int(cand_local.size)
                stats["vectors_pruned_subvec"] += m - n_cand
                if n_cand == 0:
                    return
                if n_cand * 3 <= m:
                    tail_sub = slab.tail_i16[start + cand_local].astype(np.float64)
                    tail_sc = np.rint(tail_sub @ q_tail_f64).astype(np.int64)
                    stats["dots_computed"] += n_cand
                    full_sc = head_sc[cand_local] + tail_sc
                    for pos_k in range(n_cand):
                        loc_i = int(cand_local[pos_k])
                        entry = (-int(full_sc[pos_k]), slab.sids[start + loc_i])
                        if entry < top[-1]:
                            bisect.insort(top, entry)
                            top.pop()
                    return
                # Contiguous tail fallback if >33% survive
                tail_sc_all = np.rint(slab.tail_i16[start:stop].astype(np.float64) @ q_tail_f64).astype(np.int64)
                stats["dots_computed"] += m
                _merge_block_scores(top, top_k, head_sc + tail_sc_all, slab.sids, start)
                return

            # Fast Path B: Exact 0-ULP Per-Vector Shift-Adaptive hi8 Sub-Vector Pruning
            if (
                use_hi8
                and slab.hi8_f32 is not None
                and slab.hi8_shifts is not None
                and slab.hi8_sq_h2 is not None
                and slab.hi8_sq_e2 is not None
                and q_hi8_f32 is not None
                and len(top) == top_k
            ):
                tau = -top[-1][0]
                sx_v = slab.hi8_shifts[start:stop].astype(np.int64)
                coarse = np.rint(slab.hi8_f32[start:stop] @ q_hi8_f32).astype(np.int64)
                stats["hi8_dots_computed"] += m
                b1 = (q_sq_eq * slab.hi8_sq_h2[start:stop].astype(np.int64)) << sx_v
                b2 = q_sq_q2 * slab.hi8_sq_e2[start:stop].astype(np.int64)
                ub_vec = (coarse << (sx_v + q_hi8_shift)) + b1 + b2
                cand_local = np.flatnonzero(ub_vec >= tau)
                n_cand = int(cand_local.size)
                stats["vectors_pruned_subvec"] += m - n_cand
                if n_cand == 0:
                    return
                if n_cand * 3 <= m:
                    sub_f64 = slab.vectors_i16[start + cand_local].astype(np.float64)
                    full_sc = np.rint(sub_f64 @ q_f64).astype(np.int64)
                    stats["dots_computed"] += n_cand
                    for pos_k in range(n_cand):
                        loc_i = int(cand_local[pos_k])
                        entry = (-int(full_sc[pos_k]), slab.sids[start + loc_i])
                        if entry < top[-1]:
                            bisect.insort(top, entry)
                            top.pop()
                    return

            # Default Exact 0-ULP Full binary64 DGEMV Path
            sub_f64 = slab.vectors_i16[start:stop].astype(np.float64)
            scores = np.rint(sub_f64 @ q_f64).astype(np.int64)
            stats["dots_computed"] += m
            _merge_block_scores(top, top_k, scores, slab.sids, start)

        def _score_whole_slab_hi8(slab: _CellSlab) -> bool:
            """Score an entire cell slab via bare-metal C99 int8 or contiguous float32 hi8 SGEMV."""
            if not use_hi8 or slab.hi8_shifts is None or slab.hi8_sq_h2 is None or slab.hi8_sq_e2 is None:
                return False
            m = len(slab.sids)

            # Bare-metal C99 int8 x int8 -> int32 kernel (1 byte/dim, zero float32 widening, auto-tightening heap!)
            if self._native_lib is not None and slab.hi8_i8 is not None:
                keep_buf = np.empty(m, dtype=np.uint8)
                score_buf = np.empty(m, dtype=np.int64)
                refined_out = ctypes.c_uint32(0)
                init_floor = -top[-1][0] if len(top) == top_k else -(1 << 60)
                c_topk = top_k if top_k <= 256 else 0
                rc = self._native_lib.chord_scan_hi8_adaptive(
                    slab.hi8_i8.ctypes.data,
                    slab.hi8_shifts.ctypes.data,
                    slab.hi8_sq_h2.ctypes.data,
                    slab.hi8_sq_e2.ctypes.data,
                    slab.vectors_i16.ctypes.data,
                    q.ctypes.data,
                    int(m),
                    int(self.dim),
                    int(c_topk),
                    int(init_floor),
                    keep_buf.ctypes.data,
                    score_buf.ctypes.data,
                    ctypes.byref(refined_out),
                )
                if rc == 0:
                    n_ref = int(refined_out.value)
                    stats["hi8_dots_computed"] += m
                    stats["blocks_probed"] += len(slab.blocks)
                    stats["dots_computed"] += n_ref
                    stats["vectors_pruned_subvec"] += m - n_ref
                    kept_idx = np.flatnonzero(keep_buf)
                    for loc_i in kept_idx.tolist():
                        entry = (-int(score_buf[loc_i]), slab.sids[loc_i])
                        if len(top) < top_k:
                            bisect.insort(top, entry)
                        elif entry < top[-1]:
                            bisect.insort(top, entry)
                            top.pop()
                    return True

            if slab.hi8_f32 is None or q_hi8_f32 is None or len(top) < top_k:
                return False
            tau = -top[-1][0]
            sx_v = slab.hi8_shifts.astype(np.int64)
            coarse = np.rint(slab.hi8_f32 @ q_hi8_f32).astype(np.int64)
            stats["hi8_dots_computed"] += m
            stats["blocks_probed"] += len(slab.blocks)
            b1 = (q_sq_eq * slab.hi8_sq_h2.astype(np.int64)) << sx_v
            b2 = q_sq_q2 * slab.hi8_sq_e2.astype(np.int64)
            ub_vec = (coarse << (sx_v + q_hi8_shift)) + b1 + b2
            cand_local = np.flatnonzero(ub_vec >= tau)
            n_cand = int(cand_local.size)
            stats["vectors_pruned_subvec"] += m - n_cand
            if n_cand == 0:
                return True
            if n_cand * 3 <= m:
                sub_f64 = slab.vectors_i16[cand_local].astype(np.float64)
                full_sc = np.rint(sub_f64 @ q_f64).astype(np.int64)
                stats["dots_computed"] += n_cand
                for pos_k in range(n_cand):
                    loc_i = int(cand_local[pos_k])
                    entry = (-int(full_sc[pos_k]), slab.sids[loc_i])
                    if entry < top[-1]:
                        bisect.insort(top, entry)
                        top.pop()
                return True
            sub_f64 = slab.vectors_i16.astype(np.float64)
            full_sc = np.rint(sub_f64 @ q_f64).astype(np.int64)
            stats["dots_computed"] += m
            _merge_block_scores(top, top_k, full_sc, slab.sids, 0)
            return True

        if exact:
            ranked_cells: List[Tuple[int, str, int, _CellSlab]] = []
            for slab in active_slabs:
                cid = slab.cell_id
                u = _exact_upper_bound(
                    cid,
                    slab.min_p,
                    slab.max_p,
                    slab.max_r2,
                    slab.blk_min_p,
                    slab.blk_max_p,
                    slab.blk_max_r2,
                    slab.head_lo,
                    slab.head_hi,
                    slab.max_tail_r2,
                )
                ranked_cells.append((-u, slab.min_sid, cid, slab))
            # Prefer highest query-pole alignment first when upper bounds tie so tau tightens fast!
            ranked_cells.sort(key=lambda t: (t[0], -int(angles[t[2]]), t[1], t[2]))

            for idx_cell, (neg_u, cell_min_sid, cid, slab) in enumerate(ranked_cells):
                if len(top) == top_k:
                    if neg_u > top[-1][0]:
                        rem = ranked_cells[idx_cell:]
                        stats["cells_pruned"] += len(rem)
                        stats["blocks_pruned"] += sum(len(item[3].blocks) for item in rem)
                        break
                    if (neg_u, cell_min_sid) >= top[-1]:
                        stats["cells_pruned"] += 1
                        stats["blocks_pruned"] += len(slab.blocks)
                        continue

                stats["cells_probed"] += 1
                # When hi8 is active and prefix-tail is not tighter, run 1 contiguous slab SGEMV!
                if (
                    use_hi8
                    and (self._native_lib is not None or len(top) == top_k)
                    and not (pdim is not None and q_tail_r2 * 4 <= q2 and slab.max_tail_r2 * 4 <= slab.max_r2)
                    and _score_whole_slab_hi8(slab)
                ):
                    continue
                a_j = int(angles[cid])
                blocks = slab.blocks
                block_iter = reversed(blocks) if a_j >= 0 else iter(blocks)
                multi_block = len(blocks) > 1
                for blk in block_iter:
                    if multi_block and len(top) == top_k:
                        bu = _exact_upper_bound(
                            cid,
                            blk.min_p,
                            blk.max_p,
                            blk.max_r2,
                            blk.blk_min_p,
                            blk.blk_max_p,
                            blk.blk_max_r2,
                            blk.head_lo,
                            blk.head_hi,
                            blk.max_tail_r2,
                        )
                        if (-bu, blk.min_sid) >= top[-1]:
                            stats["blocks_pruned"] += 1
                            continue
                    stats["blocks_probed"] += 1
                    _score_block(slab, blk)
        else:
            probe_limit = (
                n_probe
                if n_probe is not None
                else min(len(active_slabs), max(1, int(math.isqrt(len(self.poles)))))
            )
            ann_cells: List[Tuple[int, int, _CellSlab]] = []
            for slab in active_slabs:
                cid = slab.cell_id
                u = _exact_upper_bound(
                    cid,
                    slab.min_p,
                    slab.max_p,
                    slab.max_r2,
                    slab.blk_min_p,
                    slab.blk_max_p,
                    slab.blk_max_r2,
                    slab.head_lo,
                    slab.head_hi,
                    slab.max_tail_r2,
                )
                # Strictly obey documented (-chord_bound, pole_index) tie order (W1-10-S01-F06)
                ann_cells.append((-u, cid, slab))
            ann_cells.sort(key=lambda t: (t[0], t[1]))
            selected = ann_cells[:probe_limit]
            stats["cells_pruned"] = len(ann_cells) - len(selected)
            stats["blocks_pruned"] = sum(len(item[2].blocks) for item in ann_cells[probe_limit:])

            for neg_u, cid, slab in selected:
                if len(top) == top_k and (neg_u, slab.min_sid) >= top[-1]:
                    stats["cells_pruned"] += 1
                    stats["blocks_pruned"] += len(slab.blocks)
                    continue
                stats["cells_probed"] += 1
                if (
                    use_hi8
                    and (self._native_lib is not None or len(top) == top_k)
                    and not (pdim is not None and q_tail_r2 * 4 <= q2 and slab.max_tail_r2 * 4 <= slab.max_r2)
                    and _score_whole_slab_hi8(slab)
                ):
                    continue
                a_j = int(angles[cid])
                blocks = slab.blocks
                block_iter = reversed(blocks) if a_j >= 0 else iter(blocks)
                multi_block = len(blocks) > 1
                for blk in block_iter:
                    if multi_block and len(top) == top_k:
                        bu = _exact_upper_bound(
                            cid,
                            blk.min_p,
                            blk.max_p,
                            blk.max_r2,
                            blk.blk_min_p,
                            blk.blk_max_p,
                            blk.blk_max_r2,
                            blk.head_lo,
                            blk.head_hi,
                            blk.max_tail_r2,
                        )
                        if (-bu, blk.min_sid) >= top[-1]:
                            stats["blocks_pruned"] += 1
                            continue
                    stats["blocks_probed"] += 1
                    _score_block(slab, blk)

        if n_live > 0:
            full_ops = stats["dots_computed"] * self.dim
            pref_ops = stats["prefix_dots_computed"] * (pdim if pdim is not None else 0)
            hi8_ops = stats["hi8_dots_computed"] * self.dim // 4  # 1-byte/dim int8 vs 4-byte/8-byte
            stats["effective_dim_ops_pct"] = round(
                100.0 * float(full_ops + pref_ops + hi8_ops) / float(n_live * self.dim),
                3,
            )

        return [(sid, -neg_sc) for neg_sc, sid in top], stats

    def canonical_digest(self) -> str:
        """Order-independent canonical SHA-256 over immutable poles and per-cell slabs."""
        with self._lock, self.cstar._lock:
            self._sync_cstar_locked()
            self._ensure_slabs_locked()
            v2_mode = (
                self._basis_f64 is not None
                or self._n_blocks > 1
                or self._prefix_dim is not None
            )
            tag = (
                b"Jubilee-FixedAnchorChordIndex-v2\0"
                if v2_mode
                else b"Jubilee-FixedAnchorChordIndex-v1\0"
            )
            h = hashlib.sha256(tag)

            def frame(blob: bytes) -> None:
                h.update(len(blob).to_bytes(8, "big"))
                h.update(blob)

            frame(struct.pack(">QQQ", self.dim, len(self.poles), self._block_size))
            if v2_mode:
                frame(
                    struct.pack(
                        ">QQQ",
                        self._n_blocks,
                        0 if self._prefix_dim is None else self._prefix_dim,
                        1 if self._basis_f64 is not None else 0,
                    )
                )
                if self._basis_f64 is not None:
                    frame(self._basis_f64.astype("<f8", copy=False).tobytes())
            frame(self.poles.astype("<i2", copy=False).tobytes())
            frame(struct.pack(">Q", len(self._items)))
            for cid, slab in enumerate(self._slabs):
                if slab is None:
                    frame(struct.pack(">QQ", cid, 0))
                    continue
                frame(
                    struct.pack(
                        ">QQqqQ",
                        cid,
                        len(slab.sids),
                        slab.min_p,
                        slab.max_p,
                        slab.max_r2,
                    )
                )
                for sid in slab.sids:
                    item = self._items[sid]
                    frame(sid.encode("utf8"))
                    frame(item.role.encode("utf8"))
                    frame(struct.pack(">qQ", item.projection, item.r2))
                frame(slab.vectors_i16.astype("<i2", copy=False).tobytes())
            return h.hexdigest()


__all__ = [
    "Q15_SCALE",
    "Q15_SCALE_SQ",
    "S",
    "S2",
    "MAX_DIM",
    "DEFAULT_SLAB_BLOCK_SIZE",
    "quantize_q15",
    "quantize",
    "dot_q15",
    "dot",
    "chord_bound",
    "chord",
    "block_chord_bound",
    "prefix_tail_bound",
    "hi8_chord_bound",
    "load_native_chord_lib",
    "pack_hi4_adaptive_per_row",
    "make_epoch0_poles",
    "make_epoch0_public_basis",
    "ChordHybridMemory",
    "FixedAnchorChordIndex",
]
