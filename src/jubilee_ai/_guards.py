"""Shared Unifying Mathematical Primitives (`M1` Total Fail-Closed Input Quotient & `M3` Injective TLV Codec).

Formal Lean 4.36.0 Lineage (`lean/JubileeUnificationM1M5.lean`, `lean/JubileeAlgebraicArmor.lean`):
  - M1 (`m1_quotient_rejects_bool_as_int`, `m1_quotient_rejects_nonfinite`,
        `m1_signed_zero_canonical_eq`, `m1_kleeneAll_pass_iff`, `m1_kleeneAll_rejects_any_invalid`)
  - M3 (`m3_encodeTLV_injective`, `m3_set_array_list_distinct_witness`, `encTuple_injective`)

Zero `assert` statements (`python -O` safe), zero heavy dependencies (NumPy + stdlib only).
"""

from __future__ import annotations

import collections
import collections.abc
import decimal
import fractions
import hashlib
import math
import numbers
import struct
import sys
from enum import Enum
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Optional, Set, Tuple

if TYPE_CHECKING:
    import numpy as np

# Conservative resource budgets enforced BEFORE conversion / allocation (Sprint 1A).
DEFAULT_MAX_CONTAINER_DEPTH: int = 128
DEFAULT_MAX_CONTAINER_ITEMS: int = 1_000_000
DEFAULT_MAX_ARRAY_ELEMENTS: int = 64_000_000
DEFAULT_MAX_ARRAY_BYTES: int = 512 * 1024 * 1024
DEFAULT_MAX_TLV_BYTES: int = 64 * 1024 * 1024

_TLV_CODEC_VERSION: int = 2


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    np_mod = sys.modules.get("numpy")
    return np_mod is not None and isinstance(value, np_mod.bool_)


# ---------------------------------------------------------------------------
# M1: Total Fail-Closed Input Quotient & Positive Kleene Gate Closure
# ---------------------------------------------------------------------------


def require_utf8_str(
    value: Any,
    name: str = "value",
    *,
    allow_empty: bool = True,
    max_bytes: Optional[int] = None,
) -> str:
    """Total fail-closed UTF-8 string guard rejecting Enum, str subclasses, and lone UTF-16 surrogates.

    NumPy `np.str_` scalars are coerced to native `str` so downstream TLV/WAL round-trips preserve
    exact M1/M3 sort coherence (`W01-A06-R2-F02`), while `StrEnum` and custom `str` subclasses fail closed.
    """
    if type(value) is not str:
        np_mod = sys.modules.get("numpy")
        if np_mod is not None and type(value) is np_mod.str_:
            value = str(value)
        else:
            raise ValueError(f"{name} must be a strict str (got {type(value).__name__}: {value!r}).")
    if not allow_empty and not value:
        raise ValueError(f"{name} must be non-empty.")
    try:
        raw = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} contains invalid UTF-8 / unpaired surrogate codepoints: {exc}") from exc
    if max_bytes is not None:
        mb = require_strict_int(max_bytes, "max_bytes", min_value=0)
        if len(raw) > mb:
            raise ValueError(f"{name} UTF-8 byte length {len(raw)} exceeds max_bytes={mb}.")
    return value


def canonical_signed_zero(value: float) -> float:
    """Canonicalize IEEE-754 `-0.0` to `+0.0` (`m1_signed_zero_canonical_eq`).

    Strictly rejects `bool`, `np.bool_`, `Enum`, strings, `complex`, non-reals, overflows, and `NaN`/`±Inf`.
    """
    if _is_bool_like(value) or isinstance(value, Enum) or not isinstance(value, numbers.Real):
        raise ValueError(f"Expected finite real number for canonical_signed_zero, got {type(value).__name__}: {value!r}.")
    try:
        f = float(value)
    except OverflowError as exc:
        raise ValueError(f"Real value overflowed float64 in canonical_signed_zero: {exc}") from exc
    if not math.isfinite(f):
        raise ValueError(f"Expected finite float for canonical_signed_zero, got {value!r}.")
    return 0.0 if f == 0.0 else f


def require_strict_int(
    value: Any,
    name: str = "value",
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Total fail-closed integer quotient (`m1_quotient_rejects_bool_as_int`).

    Rejects `bool`, `np.bool_`, `Enum` (`IntEnum`/`IntFlag`), `float`, `str`, `None`, and out-of-range integers.
    """
    if _is_bool_like(value) or isinstance(value, Enum) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a strict integer (got {type(value).__name__}: {value!r}).")
    out = int(value)
    if min_value is not None:
        if _is_bool_like(min_value) or isinstance(min_value, Enum) or not isinstance(min_value, numbers.Integral):
            raise ValueError(f"min_value for {name} must be a strict integer (got {type(min_value).__name__}: {min_value!r}).")
        lo = int(min_value)
        if out < lo:
            raise ValueError(f"{name} must be >= {lo} (got {out}).")
    if max_value is not None:
        if _is_bool_like(max_value) or isinstance(max_value, Enum) or not isinstance(max_value, numbers.Integral):
            raise ValueError(f"max_value for {name} must be a strict integer (got {type(max_value).__name__}: {max_value!r}).")
        hi = int(max_value)
        if out > hi:
            raise ValueError(f"{name} must be <= {hi} (got {out}).")
    return out


def require_finite_float(
    value: Any,
    name: str = "value",
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strict_min: bool = False,
    strict_max: bool = False,
    normalize_signed_zero: bool = True,
) -> float:
    """Total fail-closed finite float quotient (`m1_quotient_rejects_nonfinite`).

    Rejects `bool`, `np.bool_`, `Enum`, `complex`, strings, `NaN`, `±Inf`, and float64 overflows.
    """
    if _is_bool_like(value) or isinstance(value, Enum) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number (got {type(value).__name__}: {value!r}).")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float64: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {out!r}).")
    if min_value is not None:
        if _is_bool_like(min_value) or isinstance(min_value, Enum) or not isinstance(min_value, numbers.Real):
            raise ValueError(f"min_value for {name} must be a finite real number (got {type(min_value).__name__}: {min_value!r}).")
        try:
            lo = float(min_value)
        except OverflowError as exc:
            raise ValueError(f"min_value for {name} overflowed float64: {exc}") from exc
        if not math.isfinite(lo):
            raise ValueError(f"min_value for {name} must be finite (got {min_value!r}).")
        if strict_min:
            if not (out > lo):
                raise ValueError(f"{name} must be > {lo} (got {out}).")
        else:
            if not (out >= lo):
                raise ValueError(f"{name} must be >= {lo} (got {out}).")
    if max_value is not None:
        if _is_bool_like(max_value) or isinstance(max_value, Enum) or not isinstance(max_value, numbers.Real):
            raise ValueError(f"max_value for {name} must be a finite real number (got {type(max_value).__name__}: {max_value!r}).")
        try:
            hi = float(max_value)
        except OverflowError as exc:
            raise ValueError(f"max_value for {name} overflowed float64: {exc}") from exc
        if not math.isfinite(hi):
            raise ValueError(f"max_value for {name} must be finite (got {max_value!r}).")
        if strict_max:
            if not (out < hi):
                raise ValueError(f"{name} must be < {hi} (got {out}).")
        else:
            if not (out <= hi):
                raise ValueError(f"{name} must be <= {hi} (got {out}).")
    return canonical_signed_zero(out) if normalize_signed_zero else out


def _check_ndarray_numeric_finite(
    arr: "np.ndarray",
    name: str,
    *,
    allow_bool: bool,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    max_elements: int = DEFAULT_MAX_ARRAY_ELEMENTS,
    max_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
) -> None:
    import numpy as np

    if depth > max_depth:
        raise ValueError(f"{name} exceeded maximum structured dtype nesting depth ({max_depth}).")
    if int(arr.size) > max_elements:
        raise ValueError(f"{name} element count {arr.size} exceeds max_elements={max_elements}.")
    if int(arr.nbytes) > max_bytes:
        raise ValueError(f"{name} byte size {arr.nbytes} exceeds max_bytes={max_bytes}.")

    dt = arr.dtype
    if dt.hasobject:
        raise ValueError(f"{name} must not have object dtype (got {dt}).")
    if dt.fields is not None:
        names = dt.names or ()
        if not names:
            raise ValueError(f"{name} has empty structured void dtype {dt}.")
        for fname in names:
            _check_ndarray_numeric_finite(
                arr[fname],
                f"{name}[{fname!r}]",
                allow_bool=allow_bool,
                depth=depth + 1,
                max_depth=max_depth,
                max_elements=max_elements,
                max_bytes=max_bytes,
            )
        return

    allowed_kinds = {"i", "u", "f", "c"} | ({"b"} if allow_bool else set())
    if dt.kind not in allowed_kinds:
        raise ValueError(f"{name} must be a numeric array (got unsupported dtype {dt}, kind={dt.kind!r}).")
    if np.issubdtype(dt, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN/Inf forbidden).")
    elif np.issubdtype(dt, np.complexfloating):
        if not (np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag))):
            raise ValueError(f"{name} contains non-finite complex values (NaN/Inf forbidden).")


def _scan_python_seq_for_forbidden(
    obj: Any,
    name: str,
    *,
    allow_bool: bool,
    seen: Set[int],
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    budget: Optional[list[int]] = None,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
    max_elements: int = DEFAULT_MAX_ARRAY_ELEMENTS,
    max_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
    target_itemsize: int = 1,
) -> None:
    """Pre-asarray recursive guard rejecting mixed `[True, 1]`, nested bool/NaT ndarrays,
    non-numeric sequences (`deque`, etc.), Enum subclasses, strings, bytes, cycles, deep nesting,
    and cumulative element/byte budget overruns BEFORE `np.asarray` allocation (`W2-10-S07-F06`)."""
    if depth > max_depth:
        raise ValueError(f"{name} exceeded maximum nesting depth ({max_depth}).")
    if budget is None:
        budget = [0, 0, 0]
    elif len(budget) < 3:
        budget.extend([0] * (3 - len(budget)))
    budget[0] += 1
    if budget[0] > max_items:
        raise ValueError(f"{name} exceeded maximum scanned object budget ({max_items}).")

    if isinstance(obj, Enum):
        raise ValueError(f"{name} must be numeric, not contain Enum element {obj!r}.")
    if _is_bool_like(obj):
        if not allow_bool:
            raise ValueError(f"{name} must be numeric, not contain bool element {obj!r}.")
        budget[1] += 1
        budget[2] += max(1, target_itemsize)
        if budget[1] > max_elements:
            raise ValueError(f"{name} cumulative element count {budget[1]} exceeds max_elements={max_elements}.")
        if budget[2] > max_bytes:
            raise ValueError(f"{name} cumulative byte size {budget[2]} exceeds max_bytes={max_bytes}.")
        return
    if isinstance(obj, (str, bytes, bytearray, memoryview, dict, set, frozenset)):
        raise ValueError(f"{name} must be numeric, not contain {type(obj).__name__} element.")

    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(obj, np_mod.ma.MaskedArray):
            raise ValueError(f"{name} must not contain MaskedArray (masked entries cannot be silently unmasked).")
        if isinstance(obj, np_mod.ndarray):
            _check_ndarray_numeric_finite(
                obj,
                name,
                allow_bool=allow_bool,
                depth=depth + 1,
                max_depth=max_depth,
                max_elements=max_elements,
                max_bytes=max_bytes,
            )
            add_elems = int(obj.size)
            add_bytes = max(int(obj.nbytes), add_elems * target_itemsize)
            budget[1] += add_elems
            budget[2] += add_bytes
            if budget[1] > max_elements:
                raise ValueError(f"{name} cumulative element count {budget[1]} exceeds max_elements={max_elements}.")
            if budget[2] > max_bytes:
                raise ValueError(f"{name} cumulative byte size {budget[2]} exceeds max_bytes={max_bytes}.")
            return
        if isinstance(obj, np_mod.generic):
            arr0 = np_mod.asarray(obj)
            _check_ndarray_numeric_finite(
                arr0,
                name,
                allow_bool=allow_bool,
                depth=depth + 1,
                max_depth=max_depth,
                max_elements=max_elements,
                max_bytes=max_bytes,
            )
            budget[1] += 1
            budget[2] += max(int(arr0.nbytes), target_itemsize)
            if budget[1] > max_elements:
                raise ValueError(f"{name} cumulative element count {budget[1]} exceeds max_elements={max_elements}.")
            if budget[2] > max_bytes:
                raise ValueError(f"{name} cumulative byte size {budget[2]} exceeds max_bytes={max_bytes}.")
            return

    if isinstance(obj, (numbers.Real, numbers.Complex)):
        if isinstance(obj, numbers.Complex) and not isinstance(obj, numbers.Real):
            try:
                r_f = float(obj.real)
                i_f = float(obj.imag)
            except OverflowError as exc:
                raise ValueError(f"{name} contains out-of-range complex leaf {obj!r}: {exc}") from exc
            if not (math.isfinite(r_f) and math.isfinite(i_f)):
                raise ValueError(f"{name} contains non-finite complex leaf {obj!r}.")
            scalar_bytes = max(16, target_itemsize)
        elif isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"{name} contains non-finite float leaf {obj!r}.")
            scalar_bytes = max(1, target_itemsize)
        else:
            scalar_bytes = max(1, target_itemsize)
        budget[1] += 1
        budget[2] += scalar_bytes
        if budget[1] > max_elements:
            raise ValueError(f"{name} cumulative element count {budget[1]} exceeds max_elements={max_elements}.")
        if budget[2] > max_bytes:
            raise ValueError(f"{name} cumulative byte size {budget[2]} exceeds max_bytes={max_bytes}.")
        return

    if isinstance(obj, (list, tuple, collections.abc.Sequence)):
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic container.")
        seen.add(oid)
        try:
            for item in obj:
                _scan_python_seq_for_forbidden(
                    item,
                    name,
                    allow_bool=allow_bool,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                    max_elements=max_elements,
                    max_bytes=max_bytes,
                    target_itemsize=target_itemsize,
                )
        finally:
            seen.discard(oid)
        return

    raise ValueError(f"{name} contains unsupported non-numeric element of type {type(obj).__name__}.")


def _normalize_ndarray_signed_zero(arr: "np.ndarray") -> "np.ndarray":
    """Canonicalize `-0.0` -> `+0.0` preserving `isinstance(out, np.ndarray)` for 0-D & N-D arrays."""
    import numpy as np

    dt = arr.dtype
    if dt.fields is not None:
        # Reject overlapping union fields during in-place -0.0 normalization (`W01-A06-R2-F06`)
        spans: List[Tuple[int, int, str]] = []
        for fname in (dt.names or ()):
            f_dt, f_off = dt.fields[fname][:2]
            spans.append((int(f_off), int(f_off) + int(f_dt.itemsize), fname))
        spans.sort()
        for idx_s in range(1, len(spans)):
            if spans[idx_s][0] < spans[idx_s - 1][1]:
                raise ValueError(
                    f"Cannot normalize signed zero on overlapping union dtype fields "
                    f"{spans[idx_s - 1][2]!r} and {spans[idx_s][2]!r}."
                )
        out = np.array(arr, copy=True, order="C")
        for fname in (dt.names or ()):
            out[fname] = _normalize_ndarray_signed_zero(out[fname])
        return out
    if np.issubdtype(dt, np.floating):
        if np.any(arr == 0.0):
            out = np.array(arr, dtype=dt, copy=True, order="C")
            flat = out.reshape(-1)
            flat[flat == 0.0] = 0.0
            return out
        return arr
    if np.issubdtype(dt, np.complexfloating):
        out = np.array(arr, dtype=dt, copy=True, order="C")
        flat = out.reshape(-1)
        real_v = flat.real
        imag_v = flat.imag
        real_v[real_v == 0.0] = 0.0
        imag_v[imag_v == 0.0] = 0.0
        return out
    return arr


def require_finite_array(
    arr: Any,
    name: str = "array",
    *,
    ndim: Optional[int] = None,
    expected_shape: Optional[Tuple[Optional[int], ...]] = None,
    dtype: Any = None,
    non_empty: bool = False,
    allow_bool: bool = False,
    normalize_signed_zero: bool = False,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    max_elements: int = DEFAULT_MAX_ARRAY_ELEMENTS,
    max_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
) -> "np.ndarray":
    """Total fail-closed NumPy array quotient rejecting bools, strings, object pointers,
    datetime64/timedelta64 NaT, void dtypes, Enum subclasses, cycles, deep nesting,
    NaN/Inf (including complex, structured, and pre-cast int64), and bad shapes.
    """
    import numpy as np

    norm_ndim: Optional[int] = None
    if ndim is not None:
        norm_ndim = require_strict_int(ndim, f"{name}.ndim", min_value=0)
    norm_expected_shape: Optional[Tuple[Optional[int], ...]] = None
    if expected_shape is not None:
        if not isinstance(expected_shape, (tuple, list)):
            raise ValueError(f"{name}.expected_shape must be a tuple/list of optional strict ints.")
        norm_expected_shape = tuple(
            None if d is None else require_strict_int(d, f"{name}.expected_shape[{ax}]", min_value=0)
            for ax, d in enumerate(expected_shape)
        )

    max_depth_i = require_strict_int(max_depth, "max_depth", min_value=1)
    max_elements_i = require_strict_int(max_elements, "max_elements", min_value=0)
    max_bytes_i = require_strict_int(max_bytes, "max_bytes", min_value=0)

    if isinstance(arr, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a np.ma.MaskedArray (masked entries cannot be silently unmasked).")

    target_itemsize = int(np.dtype(dtype).itemsize) if dtype is not None else 8

    if not isinstance(arr, np.ndarray):
        _scan_python_seq_for_forbidden(
            arr,
            name,
            allow_bool=allow_bool,
            seen=set(),
            depth=0,
            max_depth=max_depth_i,
            budget=[0, 0, 0],
            max_items=DEFAULT_MAX_CONTAINER_ITEMS,
            max_elements=max_elements_i,
            max_bytes=max_bytes_i,
            target_itemsize=target_itemsize,
        )

    try:
        raw = np.asarray(arr)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to a numeric array: {exc}") from exc

    # Check raw dtype, resource budgets & finiteness BEFORE casting to resolved_dtype (blocks [NaN, Inf] -> int64!)
    _check_ndarray_numeric_finite(
        raw,
        name,
        allow_bool=allow_bool,
        max_depth=max_depth_i,
        max_elements=max_elements_i,
        max_bytes=max_bytes_i,
    )

    if dtype is None:
        resolved_dtype = raw.dtype if raw.dtype.kind == "c" else np.dtype(np.float64)
    else:
        resolved_dtype = np.dtype(dtype)
        if raw.dtype.kind == "c" and resolved_dtype.kind != "c":
            raise ValueError(f"{name} cannot cast complex dtype {raw.dtype} to non-complex dtype {resolved_dtype}.")

    if int(raw.size) * int(resolved_dtype.itemsize) > max_bytes_i:
        raise ValueError(
            f"{name} projected cast byte size {int(raw.size) * int(resolved_dtype.itemsize)} exceeds max_bytes={max_bytes}."
        )

    if resolved_dtype.kind in ("i", "u") and raw.size > 0:
        iinfo = np.iinfo(resolved_dtype)
        lo_i = int(iinfo.min)
        hi_i = int(iinfo.max)
        if raw.dtype.kind == "f":
            # Exact integrality & range guard: blocks silent float->int truncation and overflow to INT64_MIN (`B04-F08`)
            if raw.dtype.itemsize <= 8:
                rf64 = raw.astype(np.float64)
                if bool(np.any(np.floor(rf64) != rf64)):
                    raise ValueError(
                        f"{name} cannot cast non-integer float values to integer dtype {resolved_dtype}."
                    )
                if bool(np.any((rf64 < float(lo_i)) | (rf64 >= float(hi_i + 1)))):
                    raise ValueError(
                        f"{name} contains float values outside [{lo_i}, {hi_i}] for integer dtype {resolved_dtype}."
                    )
            else:
                for fv in raw.flat:
                    if not np.isfinite(fv) or np.floor(fv) != fv:
                        raise ValueError(
                            f"{name} cannot cast non-integer float values to integer dtype {resolved_dtype}."
                        )
                    iv = int(fv)
                    if iv < lo_i or iv > hi_i:
                        raise ValueError(
                            f"{name} value {iv} outside [{lo_i}, {hi_i}] for integer dtype {resolved_dtype}."
                        )
        elif raw.dtype.kind == "u":
            u64 = raw.astype(np.uint64)
            if bool(np.any(u64 > np.uint64(hi_i))):
                raise ValueError(
                    f"{name} unsigned integer value exceeds maximum {hi_i} for dtype {resolved_dtype}."
                )
        elif raw.dtype.kind == "i":
            i64 = raw.astype(np.int64)
            if resolved_dtype.kind == "u":
                if bool(np.any(i64 < 0)) or bool(np.any(i64.astype(np.uint64) > np.uint64(hi_i))):
                    raise ValueError(
                        f"{name} signed integer value outside [0, {hi_i}] for unsigned dtype {resolved_dtype}."
                    )
            else:
                if bool(np.any((i64 < np.int64(lo_i)) | (i64 > np.int64(hi_i)))):
                    raise ValueError(
                        f"{name} signed integer value outside [{lo_i}, {hi_i}] for dtype {resolved_dtype}."
                    )

    try:
        out = np.asarray(raw, dtype=resolved_dtype)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} failed dtype cast to {resolved_dtype}: {exc}") from exc

    # Re-check post-cast finiteness (blocks float64 -> float32 overflow to Inf)
    _check_ndarray_numeric_finite(
        out,
        name,
        allow_bool=allow_bool,
        max_depth=max_depth,
        max_elements=max_elements,
        max_bytes=max_bytes,
    )

    if norm_ndim is not None and out.ndim != norm_ndim:
        raise ValueError(f"{name} must have ndim={norm_ndim} (got shape {out.shape}).")
    if norm_expected_shape is not None:
        if out.ndim != len(norm_expected_shape):
            raise ValueError(f"{name} expected ndim={len(norm_expected_shape)} (got shape {out.shape}).")
        for axis, (got_d, exp_d) in enumerate(zip(out.shape, norm_expected_shape)):
            if exp_d is not None and int(got_d) != exp_d:
                raise ValueError(f"{name} axis {axis} expected {exp_d} (got {got_d}, shape={out.shape}).")
    if non_empty and out.size == 0:
        raise ValueError(f"{name} must be non-empty (got shape {out.shape}).")
    if normalize_signed_zero:
        out = _normalize_ndarray_signed_zero(out)
    return out


def kleene_all_pass(*predicates: Any) -> bool:
    """Positive Kleene conjunction (`m1_kleeneAll_pass_iff`): returns True iff EVERY arg is strictly `True`."""
    for p in predicates:
        if p is not True:
            return False
    return True


# ---------------------------------------------------------------------------
# M3: Prefix-Free Type-Tagged Injective TLV Codec (`encode_typed_tlv`)
# ---------------------------------------------------------------------------

_TAG_NULL: bytes = b"\x00"
_TAG_BOOL: bytes = b"\x01"
_TAG_INT: bytes = b"\x02"
_TAG_FLOAT: bytes = b"\x03"
_TAG_STR: bytes = b"\x04"
_TAG_BYTES: bytes = b"\x05"
_TAG_LIST: bytes = b"\x06"
_TAG_SET: bytes = b"\x07"
_TAG_DICT: bytes = b"\x08"
_TAG_NDARRAY: bytes = b"\x09"
_TAG_TUPLE: bytes = b"\x0a"
_TAG_FROZENSET: bytes = b"\x0b"
_TAG_ENUM: bytes = b"\x0c"
_TAG_PATH: bytes = b"\x0d"
_TAG_BYTEARRAY: bytes = b"\x0e"
_TAG_MEMORYVIEW: bytes = b"\x0f"
_TAG_FRACTION: bytes = b"\x10"
_TAG_NP_SCALAR: bytes = b"\x11"
_TAG_DECIMAL: bytes = b"\x12"
_TAG_COMPLEX: bytes = b"\x13"
_TAG_STRUCTURED_NDARRAY: bytes = b"\x14"
_TAG_ORDERED_DICT: bytes = b"\x15"
_TAG_MASKED_NDARRAY: bytes = b"\x16"


def _u64_be(n: int) -> bytes:
    if n < 0 or n > (1 << 64) - 1:
        raise ValueError(f"TLV length out of uint64 bounds: {n}.")
    return struct.pack(">Q", n)


def _lp_bytes(raw: bytes) -> bytes:
    return _u64_be(len(raw)) + raw


def _canonical_le_dtype(dt: Any) -> Any:
    if dt.fields is not None or dt.itemsize <= 1:
        return dt
    if dt.byteorder == ">" or (dt.byteorder == "=" and sys.byteorder == "big"):
        return dt.newbyteorder("<")
    if dt.byteorder == "=":
        return dt.newbyteorder("<")
    return dt


def _dtype_identity_bytes(dt: Any) -> bytes:
    """Preserve explicit endianness tag and C-type char (`>f8:d` != `<f8:d` != `<f8:g`)."""
    bo = dt.byteorder
    if bo == "=":
        bo = "<" if sys.byteorder == "little" else ">"
    dt_str = bo + dt.str[1:] if dt.str and dt.str[0] in ("<", ">", "=", "|") else dt.str
    return f"{dt_str}:{dt.char}:{int(dt.itemsize)}".encode("ascii")


def _charge_tlv_bytes(budget: list[int], n_bytes: int, max_output_bytes: int) -> None:
    if len(budget) < 2:
        budget.append(0)
    budget[1] += int(n_bytes)
    if budget[1] > max_output_bytes:
        raise ValueError(
            f"encode_typed_tlv cumulative output byte size {budget[1]} exceeds max_output_bytes={max_output_bytes}."
        )


def _encode_ndarray_tlv(
    arr_in: "np.ndarray",
    *,
    normalize_signed_zero: bool = True,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    budget: Optional[list[int]] = None,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
    max_output_bytes: int = DEFAULT_MAX_TLV_BYTES,
) -> bytes:
    import numpy as np

    if depth > max_depth:
        raise ValueError(f"Structured np.ndarray exceeded maximum nesting depth ({max_depth}) in encode_typed_tlv.")
    if budget is None:
        budget = [0, 0]
    elif len(budget) < 2:
        budget.append(0)
    if isinstance(arr_in, np.ma.MaskedArray):
        raise ValueError("np.ma.MaskedArray must be encoded via _TAG_MASKED_NDARRAY, not raw _encode_ndarray_tlv.")
    if arr_in.dtype.hasobject:
        raise ValueError("Object-dtype np.ndarray forbidden in encode_typed_tlv (pointer non-determinism).")
    if int(arr_in.size) > DEFAULT_MAX_ARRAY_ELEMENTS or int(arr_in.nbytes) > min(DEFAULT_MAX_ARRAY_BYTES, max_output_bytes):
        raise ValueError(
            f"np.ndarray exceeds TLV resource budget (size={arr_in.size}, nbytes={arr_in.nbytes}, max_output_bytes={max_output_bytes})."
        )

    # Capture EXACT shape & ndim BEFORE creating a contiguous copy (`np.ascontiguousarray` coerces 0-D -> 1-D!).
    orig_ndim = int(arr_in.ndim)
    orig_shape = tuple(int(d) for d in arr_in.shape)
    shape_bytes = _u64_be(orig_ndim) + b"".join(_u64_be(d) for d in orig_shape)

    if arr_in.dtype.fields is not None:
        names = arr_in.dtype.names or ()
        meta_bytes = _u64_be(int(arr_in.dtype.itemsize)) + (b"\x01" if bool(arr_in.dtype.isalignedstruct) else b"\x00")
        _charge_tlv_bytes(budget, 1 + 8 + len(meta_bytes) + 8 + len(shape_bytes) + 8, max_output_bytes)
        field_chunks: list[bytes] = []
        for fname in names:
            budget[0] += 1
            if budget[0] > max_items:
                raise ValueError(
                    f"Structured np.ndarray exceeded maximum encoded item budget ({max_items}) in encode_typed_tlv."
                )
            finfo = arr_in.dtype.fields[fname]
            foffset = int(finfo[1])
            ftitle_raw = None if len(finfo) < 3 else finfo[2]
            sub_arr = arr_in[fname]
            fname_b = require_utf8_str(fname, "structured_field_name").encode("utf-8")
            _charge_tlv_bytes(budget, 8 + len(fname_b) + 8 + 8, max_output_bytes)
            ftitle_tlv = _encode_typed_tlv_inner(
                ftitle_raw,
                set(),
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            field_chunks.append(
                _lp_bytes(fname_b)
                + _u64_be(foffset)
                + _lp_bytes(ftitle_tlv)
                + _encode_ndarray_tlv(
                    sub_arr,
                    normalize_signed_zero=normalize_signed_zero,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                    max_output_bytes=max_output_bytes,
                )
            )
        out_struct = (
            _TAG_STRUCTURED_NDARRAY
            + _lp_bytes(meta_bytes)
            + _lp_bytes(shape_bytes)
            + _u64_be(len(field_chunks))
            + b"".join(field_chunks)
        )
        return out_struct

    if arr_in.dtype.kind in ("M", "m"):
        if np.any(np.isnat(arr_in)):
            raise ValueError(f"Non-finite NaT value in {arr_in.dtype} np.ndarray forbidden in encode_typed_tlv.")
    elif arr_in.dtype.kind == "V":
        raise ValueError(f"Opaque void dtype {arr_in.dtype} forbidden in encode_typed_tlv.")

    dt_identity = _dtype_identity_bytes(arr_in.dtype)
    arr = np.array(arr_in, copy=True, order="C")
    if arr.dtype.kind == "b":
        # `np.asarray` preserves 0-D `shape=()` under NumPy 2.x (avoids scalar collapse crash `B04-F07`)
        arr = np.asarray(arr != 0, dtype=np.bool_)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite float in np.ndarray forbidden in encode_typed_tlv.")
        if normalize_signed_zero:
            arr = _normalize_ndarray_signed_zero(arr)
    elif np.issubdtype(arr.dtype, np.complexfloating):
        if not (np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag))):
            raise ValueError("Non-finite complex entry in np.ndarray forbidden in encode_typed_tlv.")
        if normalize_signed_zero:
            arr = _normalize_ndarray_signed_zero(arr)

    le_dt = _canonical_le_dtype(arr.dtype)
    if arr.dtype != le_dt:
        arr = np.asarray(arr.astype(le_dt), order="C")
    else:
        arr = np.asarray(arr, order="C")

    _charge_tlv_bytes(budget, 1 + 8 + len(dt_identity) + 8 + len(shape_bytes) + 8 + int(arr_in.nbytes), max_output_bytes)
    raw_bytes = arr.tobytes()
    if arr.dtype.kind == "U" and raw_bytes:
        u32 = np.frombuffer(raw_bytes, dtype="<u4")
        if bool(np.any((u32 >= 0xD800) & (u32 <= 0xDFFF))) or bool(np.any(u32 > 0x10FFFF)):
            raise ValueError(
                "Unpaired UTF-16 surrogate or invalid Unicode scalar in <U np.ndarray forbidden in encode_typed_tlv."
            )

    return _TAG_NDARRAY + _lp_bytes(dt_identity) + _lp_bytes(shape_bytes) + _lp_bytes(raw_bytes)


def _canonical_decimal_components(obj: decimal.Decimal) -> Tuple[bytes, bytes, int]:
    """Context-independent exact Decimal canonicalization using only `as_tuple()` integer arithmetic."""
    tup = obj.as_tuple()
    if not isinstance(tup.exponent, int):
        raise ValueError(f"Non-finite Decimal {obj!r} forbidden in encode_typed_tlv.")
    digits = list(tup.digits)
    exp_i = int(tup.exponent)
    first_nz = 0
    n_dig = len(digits)
    while first_nz < n_dig and digits[first_nz] == 0:
        first_nz += 1
    if first_nz == n_dig:
        return b"\x00", b"\x00", 0
    digits = digits[first_nz:]
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exp_i += 1
    return (b"\x01" if tup.sign else b"\x00"), bytes(digits), exp_i


def _encode_memoryview_tlv(
    mv: memoryview,
    *,
    normalize_signed_zero: bool = True,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    budget: Optional[list[int]] = None,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
    max_output_bytes: int = DEFAULT_MAX_TLV_BYTES,
) -> bytes:
    """Encode memoryview preserving format, ndim, shape, and delegating payload validation/framing
    to `_encode_ndarray_tlv` (eliminating padded-struct heap leaks and validating all structured fields)."""
    import numpy as np

    fmt_b = require_utf8_str(str(mv.format), "memoryview.format").encode("utf-8")
    ndim = int(mv.ndim)
    shape = tuple(int(d) for d in mv.shape)
    shape_bytes = _u64_be(ndim) + b"".join(_u64_be(d) for d in shape)
    if int(mv.nbytes) > min(DEFAULT_MAX_ARRAY_BYTES, max_output_bytes):
        raise ValueError(f"memoryview byte size {mv.nbytes} exceeds max_bytes={min(DEFAULT_MAX_ARRAY_BYTES, max_output_bytes)}.")
    try:
        arr = np.asarray(mv)
    except Exception as exc:
        raise ValueError(f"Unsupported memoryview layout for encode_typed_tlv: {exc}") from exc
    if arr.dtype.hasobject:
        raise ValueError("Object-backed memoryview forbidden in encode_typed_tlv.")
    if arr.dtype.kind == "b":
        arr = np.asarray(arr != 0, dtype=np.bool_)
    payload_tlv = _encode_ndarray_tlv(
        arr,
        normalize_signed_zero=normalize_signed_zero,
        depth=depth + 1,
        max_depth=max_depth,
        budget=budget,
        max_items=max_items,
        max_output_bytes=max_output_bytes,
    )
    if budget is not None:
        _charge_tlv_bytes(budget, 1 + 8 + len(fmt_b) + 8 + len(shape_bytes) + 8, max_output_bytes)
    return _TAG_MEMORYVIEW + _lp_bytes(fmt_b) + _lp_bytes(shape_bytes) + _lp_bytes(payload_tlv)


def _encode_typed_tlv_inner(
    obj: Any,
    seen: Set[int],
    *,
    depth: int,
    max_depth: int,
    budget: list[int],
    max_items: int,
    max_output_bytes: int = DEFAULT_MAX_TLV_BYTES,
) -> bytes:
    if depth > max_depth:
        raise ValueError(f"Container exceeded maximum nesting depth ({max_depth}) in encode_typed_tlv.")
    budget[0] += 1
    if budget[0] > max_items:
        raise ValueError(f"Object exceeded maximum encoded item budget ({max_items}) in encode_typed_tlv.")

    if obj is None:
        _charge_tlv_bytes(budget, 1, max_output_bytes)
        return _TAG_NULL

    # Enum MUST precede str/int because StrEnum / IntEnum inherit from str/int!
    if isinstance(obj, Enum):
        cls_name = require_utf8_str(f"{type(obj).__module__}.{type(obj).__qualname__}", "enum_class").encode("utf-8")
        mem_name = require_utf8_str(str(obj.name), "enum_name").encode("utf-8")
        _charge_tlv_bytes(budget, 1 + 8 + len(cls_name) + 8 + len(mem_name), max_output_bytes)
        return (
            _TAG_ENUM
            + _lp_bytes(cls_name)
            + _lp_bytes(mem_name)
            + _encode_typed_tlv_inner(
                obj.value,
                seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
        )

    # Exact-type dispatch for built-ins prevents subclass collision smuggling (OrderedDict, defaultdict, custom Real/int/str)
    obj_type = type(obj)

    if obj_type is bool:
        _charge_tlv_bytes(budget, 2, max_output_bytes)
        return _TAG_BOOL + (b"\x01" if obj else b"\x00")

    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.generic):
        # Preserve exact NumPy scalar dtype (`np.float32(1.5) != np.float64(1.5) != np.longdouble(1.5) != 1.5`)
        arr0 = np_mod.asarray(obj)
        _charge_tlv_bytes(budget, 1, max_output_bytes)
        return _TAG_NP_SCALAR + _encode_ndarray_tlv(
            arr0,
            depth=depth + 1,
            max_depth=max_depth,
            budget=budget,
            max_items=max_items,
            max_output_bytes=max_output_bytes,
        )

    if obj_type is fractions.Fraction:
        num = int(obj.numerator)
        den = int(obj.denominator)
        nb = num.to_bytes(max(1, (num.bit_length() + 8) // 8), byteorder="big", signed=True)
        db = den.to_bytes(max(1, (den.bit_length() + 8) // 8), byteorder="big", signed=True)
        _charge_tlv_bytes(budget, 1 + 8 + len(nb) + 8 + len(db), max_output_bytes)
        return _TAG_FRACTION + _lp_bytes(nb) + _lp_bytes(db)

    if obj_type is decimal.Decimal:
        sign_b, dig_b, exp_i = _canonical_decimal_components(obj)
        exp_b = exp_i.to_bytes(max(1, (exp_i.bit_length() + 8) // 8), byteorder="big", signed=True)
        _charge_tlv_bytes(budget, 2 + 8 + len(dig_b) + 8 + len(exp_b), max_output_bytes)
        return _TAG_DECIMAL + sign_b + _lp_bytes(dig_b) + _lp_bytes(exp_b)

    if obj_type is int:
        iv = int(obj)
        nbytes = max(1, (iv.bit_length() + 8) // 8)
        _charge_tlv_bytes(budget, 1 + 8 + nbytes, max_output_bytes)
        raw_i = iv.to_bytes(nbytes, byteorder="big", signed=True)
        return _TAG_INT + _lp_bytes(raw_i)

    if obj_type is float:
        fv = canonical_signed_zero(obj)
        _charge_tlv_bytes(budget, 9, max_output_bytes)
        return _TAG_FLOAT + struct.pack(">d", fv)

    if obj_type is complex:
        rv = canonical_signed_zero(obj.real)
        iv_f = canonical_signed_zero(obj.imag)
        _charge_tlv_bytes(budget, 17, max_output_bytes)
        return _TAG_COMPLEX + struct.pack(">dd", rv, iv_f)

    if isinstance(obj, PurePath):
        flavor_b = require_utf8_str(f"{obj_type.__module__}.{obj_type.__qualname__}", "path_class").encode("utf-8")
        part_chunks = [_lp_bytes(require_utf8_str(part, "path_part").encode("utf-8")) for part in obj.parts]
        _charge_tlv_bytes(budget, 1 + 8 + len(flavor_b) + 8 + sum(len(c) for c in part_chunks), max_output_bytes)
        return _TAG_PATH + _lp_bytes(flavor_b) + _u64_be(len(part_chunks)) + b"".join(part_chunks)

    if obj_type is str:
        raw_s = require_utf8_str(obj, "str").encode("utf-8")
        _charge_tlv_bytes(budget, 1 + 8 + len(raw_s), max_output_bytes)
        return _TAG_STR + _lp_bytes(raw_s)

    if obj_type is bytes:
        _charge_tlv_bytes(budget, 1 + 8 + len(obj), max_output_bytes)
        return _TAG_BYTES + _lp_bytes(obj)

    if obj_type is bytearray:
        _charge_tlv_bytes(budget, 1 + 8 + len(obj), max_output_bytes)
        return _TAG_BYTEARRAY + _lp_bytes(bytes(obj))

    if obj_type is memoryview:
        return _encode_memoryview_tlv(
            obj,
            depth=depth + 1,
            max_depth=max_depth,
            budget=budget,
            max_items=max_items,
            max_output_bytes=max_output_bytes,
        )

    if np_mod is not None:
        if obj_type is np_mod.ma.MaskedArray:
            data_tlv = _encode_ndarray_tlv(
                np_mod.asarray(obj.data),
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            mask_tlv = _encode_ndarray_tlv(
                np_mod.asarray(np_mod.ma.getmaskarray(obj), dtype=np_mod.bool_),
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            fill_tlv = _encode_typed_tlv_inner(
                obj.fill_value,
                seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            _charge_tlv_bytes(budget, 1 + 24, max_output_bytes)
            return _TAG_MASKED_NDARRAY + _lp_bytes(data_tlv) + _lp_bytes(mask_tlv) + _lp_bytes(fill_tlv)
        if obj_type is np_mod.ndarray:
            return _encode_ndarray_tlv(
                obj,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )

    if obj_type is list:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic list forbidden in encode_typed_tlv.")
        seen.add(oid)
        try:
            _charge_tlv_bytes(budget, 9, max_output_bytes)
            parts = [
                _encode_typed_tlv_inner(
                    item,
                    seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                    max_output_bytes=max_output_bytes,
                )
                for item in obj
            ]
            return _TAG_LIST + _u64_be(len(parts)) + b"".join(parts)
        finally:
            seen.discard(oid)

    if obj_type is tuple:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic tuple forbidden in encode_typed_tlv.")
        seen.add(oid)
        try:
            _charge_tlv_bytes(budget, 9, max_output_bytes)
            parts = [
                _encode_typed_tlv_inner(
                    item,
                    seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                    max_output_bytes=max_output_bytes,
                )
                for item in obj
            ]
            return _TAG_TUPLE + _u64_be(len(parts)) + b"".join(parts)
        finally:
            seen.discard(oid)

    if obj_type is set:
        _charge_tlv_bytes(budget, 9, max_output_bytes)
        parts = sorted(
            _encode_typed_tlv_inner(
                item,
                seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            for item in obj
        )
        return _TAG_SET + _u64_be(len(parts)) + b"".join(parts)

    if obj_type is frozenset:
        _charge_tlv_bytes(budget, 9, max_output_bytes)
        parts = sorted(
            _encode_typed_tlv_inner(
                item,
                seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
                max_output_bytes=max_output_bytes,
            )
            for item in obj
        )
        return _TAG_FROZENSET + _u64_be(len(parts)) + b"".join(parts)

    if obj_type is collections.OrderedDict:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic OrderedDict forbidden in encode_typed_tlv.")
        seen.add(oid)
        try:
            _charge_tlv_bytes(budget, 9, max_output_bytes)
            od_items: list[bytes] = []
            for k, v in obj.items():
                if type(k) is not str:
                    raise TypeError(
                        f"encode_typed_tlv requires strict str dictionary keys; got {type(k).__name__}."
                    )
                kb = require_utf8_str(k, "dict_key").encode("utf-8")
                _charge_tlv_bytes(budget, 8 + len(kb), max_output_bytes)
                od_items.append(
                    _lp_bytes(kb)
                    + _encode_typed_tlv_inner(
                        v,
                        seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        budget=budget,
                        max_items=max_items,
                        max_output_bytes=max_output_bytes,
                    )
                )
            return _TAG_ORDERED_DICT + _u64_be(len(od_items)) + b"".join(od_items)
        finally:
            seen.discard(oid)

    if obj_type is dict:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic dict forbidden in encode_typed_tlv.")
        seen.add(oid)
        try:
            _charge_tlv_bytes(budget, 9, max_output_bytes)
            items: list[Tuple[bytes, bytes]] = []
            for k, v in obj.items():
                if type(k) is not str:
                    raise TypeError(
                        f"encode_typed_tlv requires strict str dictionary keys to prevent key-collision smuggling; got {type(k).__name__}."
                    )
                kb = require_utf8_str(k, "dict_key").encode("utf-8")
                _charge_tlv_bytes(budget, 8 + len(kb), max_output_bytes)
                items.append(
                    (
                        kb,
                        _encode_typed_tlv_inner(
                            v,
                            seen,
                            depth=depth + 1,
                            max_depth=max_depth,
                            budget=budget,
                            max_items=max_items,
                            max_output_bytes=max_output_bytes,
                        ),
                    )
                )
            items.sort(key=lambda kv: kv[0])
            body = b"".join(_lp_bytes(kb) + vb for kb, vb in items)
            return _TAG_DICT + _u64_be(len(items)) + body
        finally:
            seen.discard(oid)

    raise TypeError(f"Unsupported type for injective TLV encoding: {type(obj).__name__}.")


def encode_typed_tlv(
    obj: Any,
    *,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
    max_output_bytes: int = DEFAULT_MAX_TLV_BYTES,
) -> bytes:
    """Prefix-free type-tagged injective TLV encoding (`lean/JubileeUnificationM1M5.lean:m3_encodeTLV_injective`).

    Guarantees zero cross-type, shape, endianness, layout, or delimiter collisions across Python & NumPy:
      - `frozenset({2, 1})` != `{1, 2}` != `np.array([1, 2])` != `[1, 2]` != `(1, 2)`
      - `np.array(True)` (0-D) != `np.array([True])` (1-D)
      - `True` != `1` != `1.0` != `np.float32(1.0)` != `np.float64(1.0)` != `np.longdouble(1.0)`
      - `dtype('>f8')` != `dtype('<f8')`; structured offset/itemsize/align/title preserved
      - `Decimal` exact context-independent canonicalization via `as_tuple()`
      - `memoryview` format/ndim/shape preserved and float NaN/Inf rejected
      - `PurePosixPath` != `PureWindowsPath`, `Enum` != raw value, `bytes` != `bytearray`, `Fraction` exact
      - `-0.0` canonicalized identically to `+0.0` across floats, complex (0-D & N-D), and structured arrays
      - `NaN`/`±Inf`/`NaT`, lone UTF-16 surrogates, cyclic containers, depth overflow, cumulative output byte overflow,
        and non-`str` dict keys rejected fail-closed.
    """
    md = require_strict_int(max_depth, "max_depth", min_value=1)
    mi = require_strict_int(max_items, "max_items", min_value=1)
    mb = require_strict_int(max_output_bytes, "max_output_bytes", min_value=1)
    return _encode_typed_tlv_inner(
        obj, set(), depth=0, max_depth=md, budget=[0, 0], max_items=mi, max_output_bytes=mb
    )


def sha256_typed_tlv(
    obj: Any,
    *,
    max_depth: int = DEFAULT_MAX_CONTAINER_DEPTH,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
    max_output_bytes: int = DEFAULT_MAX_TLV_BYTES,
) -> str:
    """SHA-256 hex digest over prefix-free type-tagged injective TLV bytes (`M3`)."""
    return hashlib.sha256(
        encode_typed_tlv(obj, max_depth=max_depth, max_items=max_items, max_output_bytes=max_output_bytes)
    ).hexdigest()


__all__ = [
    "DEFAULT_MAX_CONTAINER_DEPTH",
    "DEFAULT_MAX_CONTAINER_ITEMS",
    "DEFAULT_MAX_ARRAY_ELEMENTS",
    "DEFAULT_MAX_ARRAY_BYTES",
    "require_utf8_str",
    "canonical_signed_zero",
    "require_strict_int",
    "require_finite_float",
    "require_finite_array",
    "kleene_all_pass",
    "encode_typed_tlv",
    "sha256_typed_tlv",
]
