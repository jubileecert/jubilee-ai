"""Plane 1 (D_audit): Append-only WAL, SHA-256 receipts, C* Two-Phase Semilattice, and Root Credentials.

Formal Lean 4.36.0 Lineage (`lean/JubileeAlgebraicArmor.lean`, `lean/JubileeV1Capstone.lean`,
`lean/MaxwellUnificationKernel.lean`, `lean/SR47SiliconCertification.lean`, `lean/LifelongJubileeTrack4.lean`):
  - Two-World split (`D_audit ->> D_serve`), sticky `C*` anti-shadowing & 4-state CRDT join (`Law 2`)
  - Prefix-free tagged canonical serialization functor (`Law 1`: `encTuple_injective`)
  - Single-shot epoch-bound consolidation nonces (`Law 6`: `epoch_nonce_replay_impossible`)
  - Experiment C.6 Atomic WAL Crash-Cut Dichotomy + Unconditional High-Water-Mark Anti-Rollback (`Law 5`)
  - Three-verb homeostatic fuel account (`HomeostaticFuelAccount`) & RevocabilityTier governance
"""

from __future__ import annotations

import collections.abc
import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import stat
import struct
import sys
import threading
import time
import types
import weakref
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

if __package__:
    from ._ed25519 import (
        ed25519_is_valid_public_key,
        ed25519_public_key,
        ed25519_sign,
        ed25519_verify,
    )
    from ._guards import (
        DEFAULT_MAX_ARRAY_BYTES,
        DEFAULT_MAX_ARRAY_ELEMENTS,
        DEFAULT_MAX_CONTAINER_ITEMS,
        _encode_ndarray_tlv,
        _normalize_ndarray_signed_zero,
        canonical_signed_zero as _guards_canonical_signed_zero,
        encode_typed_tlv,
        require_finite_float as _guards_require_finite_float,
        require_strict_int as _guards_require_strict_int,
        require_utf8_str as _guards_require_utf8_str,
        sha256_typed_tlv,
    )
else:
    import importlib.util as _importlib_util

    def _load_sibling_mod(mod_name: str, filename: str) -> Any:
        p = Path(__file__).with_name(filename)
        spec = _importlib_util.spec_from_file_location(mod_name, str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load sibling {filename} from {p}")
        mod = _importlib_util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    _g_mod = _load_sibling_mod("_jubilee_prod_guards", "_guards.py")
    _ed_mod = _load_sibling_mod("_jubilee_prod_ed25519", "_ed25519.py")
    DEFAULT_MAX_ARRAY_BYTES = _g_mod.DEFAULT_MAX_ARRAY_BYTES
    DEFAULT_MAX_ARRAY_ELEMENTS = _g_mod.DEFAULT_MAX_ARRAY_ELEMENTS
    DEFAULT_MAX_CONTAINER_ITEMS = _g_mod.DEFAULT_MAX_CONTAINER_ITEMS
    _encode_ndarray_tlv = _g_mod._encode_ndarray_tlv
    _normalize_ndarray_signed_zero = _g_mod._normalize_ndarray_signed_zero
    encode_typed_tlv = _g_mod.encode_typed_tlv
    _guards_canonical_signed_zero = _g_mod.canonical_signed_zero
    _guards_require_finite_float = _g_mod.require_finite_float
    _guards_require_strict_int = _g_mod.require_strict_int
    _guards_require_utf8_str = _g_mod.require_utf8_str
    sha256_typed_tlv = _g_mod.sha256_typed_tlv
    ed25519_is_valid_public_key = _ed_mod.ed25519_is_valid_public_key
    ed25519_public_key = _ed_mod.ed25519_public_key
    ed25519_sign = _ed_mod.ed25519_sign
    ed25519_verify = _ed_mod.ed25519_verify

if TYPE_CHECKING:
    import numpy as np

WAL_MAGIC: bytes = b"CATHWAL1"
WAL_V2_MAGIC: bytes = b"CATHWAL2"
IMG_MAGIC: bytes = b"CATHIMG1"
IMG_V2_MAGIC: bytes = b"CATHIMG2"
HWM_MAGIC: bytes = b"CATHHWM1"
HWM_V2_MAGIC: bytes = b"CATHHWM2"
DELTA_MAGIC: bytes = b"CATHDEL1"
GENESIS_HASH: str = "0" * 64
_U64_MAX: int = (1 << 64) - 1
_U32_MAX: int = (1 << 32) - 1

DEFAULT_MAX_JSON_DEPTH: int = 64
DEFAULT_MAX_JSON_BYTES: int = 16 * 1024 * 1024

_WAL_DIR_LOCKS_GUARD = threading.Lock()
_WAL_DIR_LOCKS: "weakref.WeakValueDictionary[str, threading.RLock]" = weakref.WeakValueDictionary()
_OS_LOCK_TLS = threading.local()


def _canonical_dir_key(work_dir: Path) -> str:
    """Canonical directory identity rejecting symlink/junction ancestors and stripping Windows `\\\\?\\` prefixes."""
    abs_p = Path(os.path.abspath(str(work_dir)))
    cur = abs_p
    visited: Set[str] = set()
    while True:
        cur_s = str(cur)
        if cur_s in visited:
            break
        visited.add(cur_s)
        try:
            pst = os.lstat(cur)
        except FileNotFoundError:
            pst = None
        except OSError as exc:
            raise ValueError(f"UNSAFE_WAL_DIR: cannot stat WAL directory path {cur_s!r}: {exc}") from exc
        if pst is not None:
            if stat.S_ISLNK(pst.st_mode):
                raise ValueError(f"UNSAFE_WAL_DIR: refusing symlink in WAL directory path {cur_s!r}.")
            if os.name == "nt" and bool(getattr(pst, "st_file_attributes", 0) & 0x0400):
                if cur.parent != cur:
                    raise ValueError(
                        f"UNSAFE_WAL_DIR: refusing Windows junction/reparse point in WAL directory path {cur_s!r}."
                    )
        if cur.parent == cur:
            break
        cur = cur.parent

    resolved = str(abs_p.resolve())
    if os.name == "nt" and resolved.startswith("\\\\?\\"):
        if resolved.startswith("\\\\?\\UNC\\"):
            resolved = "\\\\" + resolved[8:]
        else:
            resolved = resolved[4:]
    return os.path.normcase(resolved)


def _get_wal_dir_lock(work_dir: Path) -> threading.RLock:
    """Process-wide reentrant mutex keyed by canonical directory path (weakly cached)."""
    key = _canonical_dir_key(work_dir)
    with _WAL_DIR_LOCKS_GUARD:
        lock = _WAL_DIR_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _WAL_DIR_LOCKS[key] = lock
        return lock


def _verify_safe_local_file_path(path: Path, *, must_exist: bool = False) -> Optional[os.stat_result]:
    """Reject symlinks, NTFS reparse points, non-regular files, and multi-hardlink aliases (`W01-A02-F07`, `W1-11-S06-F08`)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        if must_exist:
            raise
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"UNSAFE_WAL_FILE: refusing symlink or non-regular file {path.name!r}.")
    if os.name == "nt" and bool(getattr(st, "st_file_attributes", 0) & 0x0400):
        raise ValueError(f"UNSAFE_WAL_FILE: refusing Windows reparse point {path.name!r}.")
    if st.st_nlink > 1:
        raise ValueError(f"UNSAFE_WAL_FILE: refusing hardlinked WAL file {path.name!r} (nlink={st.st_nlink}).")
    return st


@contextlib.contextmanager
def _interprocess_dir_lock(work_dir: Path) -> Iterator[None]:
    """Reentrant OS-level interprocess exclusive lock on `work_dir / '.wal.lock'`."""
    key = _canonical_dir_key(work_dir)
    depths: Dict[str, int] = getattr(_OS_LOCK_TLS, "depths", None)
    if depths is None:
        depths = {}
        _OS_LOCK_TLS.depths = depths
    cur_depth = depths.get(key, 0)
    if cur_depth > 0:
        depths[key] = cur_depth + 1
        try:
            yield
        finally:
            depths[key] -= 1
            if depths[key] == 0:
                del depths[key]
        return

    lock_path = work_dir / ".wal.lock"
    work_dir.mkdir(parents=True, exist_ok=True)
    _verify_safe_local_file_path(lock_path, must_exist=False)
    open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), open_flags, 0o600)
    locked = False
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
            raise ValueError(
                f"UNSAFE_WAL_FILE: refusing hardlinked or non-regular lock file {lock_path.name!r} (nlink={fst.st_nlink})."
            )
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            delay = 0.001
            for _ in range(500):
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(delay)
                    delay = min(delay * 1.25, 0.02)
            if not locked:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                locked = True
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True

        depths[key] = 1
        try:
            yield
        finally:
            depths[key] -= 1
            if depths[key] == 0:
                del depths[key]
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


class ExternalAnchorBackend(Protocol):
    """Optional external monotonic anchor (e.g., TPM 2.0 NV counter / KMS conditional write)
    to defend against whole-directory disk snapshot rollbacks (`Wall F3`)."""

    def read_anchor(self, store_key: str) -> Optional[Tuple[int, int, str]]:
        ...

    def write_anchor(self, store_key: str, snapshot_epoch: int, commit_epoch: int, tip_digest: str) -> None:
        ...


class RevocabilityTier(str, Enum):
    """Three-tier revocability governance contract (`LifelongJubileeTrack4.RevocabilityTier`)."""

    SINGLE_RECORD_GDPR_EXACT_A2 = "SingleRecordGDPR_ExactA2"
    TIME_LOCKED = "TimeLocked"
    PUBLIC_IRREVOCABLE = "PublicIrrevocable"


def _require_strict_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Validate that `value` is a true integer (`M1` total fail-closed quotient)."""
    return _guards_require_strict_int(value, name, min_value=min_value, max_value=max_value)


_LOWER_HEX_CHARS: FrozenSet[str] = frozenset("0123456789abcdef")


def _safe_compare_hex(expected: str, candidate: Any, *, expected_len: int = 64) -> bool:
    """Constant-time ASCII hex comparison that NEVER raises TypeError or UnicodeEncodeError."""
    if type(candidate) is not str or type(expected) is not str:
        return False
    if len(candidate) != expected_len or len(expected) != expected_len:
        return False
    if not candidate.isascii() or not expected.isascii():
        return False
    return hmac.compare_digest(expected.encode("ascii"), candidate.encode("ascii"))


def _is_valid_hex_str(value: Any, *, expected_len: int = 64) -> bool:
    """Strict canonical lowercase hex predicate rejecting whitespace, uppercase, Enum, and str subclasses."""
    return (
        type(value) is str
        and len(value) == expected_len
        and all(ch in _LOWER_HEX_CHARS for ch in value)
    )


def _deep_freeze_json(obj: Any) -> Any:
    """Recursively freeze sanitized JSON containers (`dict` -> `MappingProxyType`, `list` -> `tuple`)."""
    if isinstance(obj, collections.abc.Mapping):
        return types.MappingProxyType({k: _deep_freeze_json(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_deep_freeze_json(v) for v in obj)
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}.")


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key forbidden: {k!r}.")
        out[k] = v
    return out


def _check_json_nesting_depth_nonrecursive(text: str, max_depth: int) -> None:
    """O(N) iterative RFC-8259 container depth check preventing CPython json.loads RecursionError (`W01-A06-R2-F05`)."""
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[" or ch == "{":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth {depth} exceeds max_depth={max_depth}.")
        elif ch == "]" or ch == "}":
            depth -= 1


def loads_strict_json(
    raw: bytes | str,
    *,
    max_bytes: int = DEFAULT_MAX_JSON_BYTES,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> Any:
    """Strict RFC-8259 JSON loader rejecting NaN/Infinity, duplicate keys, lone surrogates,
    oversized inputs, and deeply nested payloads before downstream allocation."""
    mb = _require_strict_int(max_bytes, "max_bytes", min_value=0)
    md = _require_strict_int(max_depth, "max_depth", min_value=1)
    if isinstance(raw, memoryview):
        if raw.nbytes > mb:
            raise ValueError(f"JSON payload size {raw.nbytes} exceeds max_bytes={mb}.")
        text = bytes(raw).decode("utf-8", errors="strict")
    elif isinstance(raw, (bytes, bytearray)):
        if len(raw) > mb:
            raise ValueError(f"JSON payload size {len(raw)} exceeds max_bytes={mb}.")
        text = bytes(raw).decode("utf-8", errors="strict")
    elif isinstance(raw, str) and not isinstance(raw, Enum):
        text = _guards_require_utf8_str(raw, "json_text", max_bytes=mb)
    else:
        raise TypeError(f"loads_strict_json expects bytes or str, got {type(raw).__name__}.")
    _check_json_nesting_depth_nonrecursive(text, md)
    parsed = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    return sanitize_for_json(parsed, max_depth=md)


def can_graduate_to_class_w(
    current_cycle: int,
    tier: RevocabilityTier | str,
    unlock_cycle: int,
    consent_valid: bool,
) -> Tuple[bool, str]:
    """Fail-closed graduation gate matching Lean `LifelongJubileeTrack4.canGraduateToClassW`."""
    tier_enum = RevocabilityTier(tier)
    cur_c = _require_strict_int(current_cycle, "current_cycle")
    unl_c = _require_strict_int(unlock_cycle, "unlock_cycle")
    if cur_c < 0 or unl_c < 0:
        return False, f"REJECT_NEGATIVE_CYCLE:{cur_c},{unl_c}"
    if tier_enum == RevocabilityTier.SINGLE_RECORD_GDPR_EXACT_A2:
        return False, "REJECT_GDPR_TIER_IMMUTABLY_REVOCABLE"
    if not isinstance(consent_valid, bool) or not consent_valid:
        return False, "REJECT_INVALID_OR_MISSING_ROOT_CONSENT"
    if tier_enum == RevocabilityTier.TIME_LOCKED and cur_c < unl_c:
        return False, f"REJECT_TIMELOCK_ACTIVE:{cur_c}<{unl_c}"
    if tier_enum in (RevocabilityTier.TIME_LOCKED, RevocabilityTier.PUBLIC_IRREVOCABLE):
        return True, "ELIGIBLE_FOR_CLASS_W"
    return False, "REJECT_UNKNOWN_TIER"


def _sanitize_for_json_inner(
    obj: Any,
    *,
    seen: Set[int],
    depth: int,
    max_depth: int,
    budget: List[int],
    max_items: int,
) -> Any:
    if depth > max_depth:
        raise ValueError(f"Canonical JSON container exceeded maximum nesting depth ({max_depth}).")
    budget[0] += 1
    if budget[0] > max_items:
        raise ValueError(f"Canonical JSON container exceeded maximum item budget ({max_items}).")

    if obj is None:
        return None
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, Enum):
        # StrEnum / IntEnum: validate underlying primitive cleanly
        return _sanitize_for_json_inner(
            obj.value,
            seen=seen,
            depth=depth + 1,
            max_depth=max_depth,
            budget=budget,
            max_items=max_items,
        )
    # Handle NumPy scalars/arrays BEFORE int/float/str because np.float64 subclasses float and np.str_ subclasses str!
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(obj, np_mod.ma.MaskedArray):
            raise TypeError("MaskedArray is forbidden in canonical JSON receipts.")
        if isinstance(obj, np_mod.ndarray):
            if obj.dtype.hasobject:
                raise TypeError("dtype=object NumPy arrays are forbidden in canonical JSON receipts.")
            if obj.dtype.kind in ("M", "m") and bool(np_mod.any(np_mod.isnat(obj))):
                raise ValueError("Non-finite NaT NumPy array forbidden in canonical JSON receipts.")
            if obj.dtype.kind == "V" and obj.dtype.fields is None:
                raise TypeError("Opaque void NumPy arrays are forbidden in canonical JSON receipts.")
            return _sanitize_for_json_inner(
                obj.tolist(),
                seen=seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
            )
        if isinstance(obj, np_mod.bool_):
            return bool(obj)
        if isinstance(obj, np_mod.integer):
            return int(obj)
        if isinstance(obj, np_mod.floating):
            val = float(obj)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite float {val!r} forbidden in canonical JSON receipts.")
            return 0.0 if val == 0.0 else val
        if isinstance(obj, np_mod.str_):
            return _guards_require_utf8_str(str(obj), "json_str")
        if isinstance(obj, np_mod.generic):
            raise TypeError(f"Unsupported NumPy scalar for canonical JSON serialization: {type(obj).__name__}.")
    if type(obj) is int:
        return int(obj)
    if type(obj) is float:
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} forbidden in canonical JSON receipts.")
        return 0.0 if obj == 0.0 else float(obj)
    if type(obj) is str:
        return _guards_require_utf8_str(obj, "json_str")
    if isinstance(obj, (dict, types.MappingProxyType)):
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic dict forbidden in canonical JSON receipts.")
        seen.add(oid)
        try:
            out: Dict[str, Any] = {}
            for k, v in obj.items():
                if type(k) is not str:
                    raise TypeError(
                        f"Canonical JSON requires strict str dictionary keys to prevent key-collision smuggling; "
                        f"got {type(k).__name__}: {k!r}."
                    )
                clean_k = _guards_require_utf8_str(k, "json_key")
                out[clean_k] = _sanitize_for_json_inner(
                    v,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                )
            return out
        finally:
            seen.discard(oid)
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in seen:
            raise ValueError("Cyclic sequence forbidden in canonical JSON receipts.")
        seen.add(oid)
        try:
            return [
                _sanitize_for_json_inner(
                    v,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    budget=budget,
                    max_items=max_items,
                )
                for v in obj
            ]
        finally:
            seen.discard(oid)
    if isinstance(obj, (set, frozenset)):
        clean_items = [
            _sanitize_for_json_inner(
                v,
                seen=seen,
                depth=depth + 1,
                max_depth=max_depth,
                budget=budget,
                max_items=max_items,
            )
            for v in obj
        ]
        return sorted(
            clean_items,
            key=lambda x: (type(x).__qualname__, json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False)),
        )
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}.")


def sanitize_for_json(
    obj: Any,
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
    max_items: int = DEFAULT_MAX_CONTAINER_ITEMS,
) -> Any:
    """Recursively detach, validate UTF-8/finiteness/cycles/depth, and convert NumPy values
    for strict RFC-8259 JSON.

    Enforces strict `str`-only UTF-8 dictionary keys and values (closing surrogate smuggling,
    int/bool/None key collisions, cycles, stack-overflow RecursionError, and caller mutation aliasing).
    """
    md = _require_strict_int(max_depth, "max_depth", min_value=1)
    mi = _require_strict_int(max_items, "max_items", min_value=1)
    return _sanitize_for_json_inner(obj, seen=set(), depth=0, max_depth=md, budget=[0], max_items=mi)


def canonical_json_bytes(obj: Any, *, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> bytes:
    """Deterministic sorted-key strict ASCII JSON with trailing LF."""
    clean = sanitize_for_json(obj, max_depth=max_depth)
    return (
        json.dumps(clean, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("ascii")


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 digest of raw bytes."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"sha256_bytes expects bytes-like input, got {type(data).__name__}.")
    return hashlib.sha256(bytes(data)).hexdigest()


def _pack_canonical_fields(*fields: bytes | str) -> bytes:
    """Injective type-tagged, length-prefixed framing for HMAC/hash inputs.

    Strictly accepts ONLY `bytes`/`bytearray`/`memoryview` (`b'B'`) or strict UTF-8 `str` (`b'S'`).
    Zero catch-all `str(...)` coercions (`TypeError` on any other type).
    """
    parts: List[bytes] = [struct.pack("<I", len(fields))]
    for item in fields:
        if isinstance(item, (bytes, bytearray, memoryview)):
            tag = b"B"
            raw = bytes(item)
        elif isinstance(item, str) and not isinstance(item, Enum):
            tag = b"S"
            raw = _guards_require_utf8_str(item, "canonical_field").encode("utf-8")
        else:
            raise TypeError(
                f"_pack_canonical_fields requires bytes-like or strict str fields, got {type(item).__name__}."
            )
        parts.append(tag)
        parts.append(struct.pack("<I", len(raw)))
        parts.append(raw)
    return b"".join(parts)


def sha256_array(arr: "np.ndarray", normalize_signed_zero: bool = False) -> str:
    """Deterministic SHA-256 digest of a NumPy array's canonical little-endian bytes + exact shape/dtype.

    Preserves 0-D vs 1-D shapes, rejects `dtype=object`, `NaT`, opaque `void`, and non-finite NaN/Inf,
    and honors `normalize_signed_zero` across float, complex (0-D & N-D), and structured arrays.
    """
    import numpy as np

    if isinstance(arr, np.ma.MaskedArray):
        raise ValueError("sha256_array forbids np.ma.MaskedArray (masked values cannot be silently unmasked).")
    raw_arr = np.asarray(arr)
    if raw_arr.dtype.hasobject:
        raise ValueError("sha256_array forbids dtype=object (non-deterministic raw memory pointers).")
    if int(raw_arr.size) > DEFAULT_MAX_ARRAY_ELEMENTS:
        raise ValueError(f"sha256_array size {raw_arr.size} exceeds max_elements={DEFAULT_MAX_ARRAY_ELEMENTS}.")
    if int(raw_arr.nbytes) > DEFAULT_MAX_ARRAY_BYTES:
        raise ValueError(f"sha256_array nbytes {raw_arr.nbytes} exceeds max_bytes={DEFAULT_MAX_ARRAY_BYTES}.")
    orig_shape = tuple(int(x) for x in raw_arr.shape)
    orig_char = raw_arr.dtype.char
    a = np.array(raw_arr, copy=True, order="C")
    if a.dtype.fields is not None:
        # Delegate structured arrays to canonical M3 TLV encoding honoring normalize_signed_zero!
        return hashlib.sha256(_encode_ndarray_tlv(a, normalize_signed_zero=normalize_signed_zero)).hexdigest()
    if a.dtype.kind in ("M", "m"):
        if np.any(np.isnat(a)):
            raise ValueError(f"sha256_array forbids non-finite NaT in {a.dtype}.")
    elif a.dtype.kind == "V":
        raise ValueError(f"sha256_array forbids opaque void dtype {a.dtype}.")
    if a.dtype.kind == "b":
        a = (a != 0).astype(np.bool_)
    elif np.issubdtype(a.dtype, np.floating):
        if not np.all(np.isfinite(a)):
            raise ValueError("sha256_array forbids non-finite NaN/Inf floating values.")
        if normalize_signed_zero:
            a = _normalize_ndarray_signed_zero(a)
    elif np.issubdtype(a.dtype, np.complexfloating):
        if not (np.all(np.isfinite(a.real)) and np.all(np.isfinite(a.imag))):
            raise ValueError("sha256_array forbids non-finite NaN/Inf complex values.")
        if normalize_signed_zero:
            a = _normalize_ndarray_signed_zero(a)
    le_dt = a.dtype if a.dtype.itemsize <= 1 else a.dtype.newbyteorder("<")
    if a.dtype != le_dt:
        a = np.array(a.astype(le_dt), copy=False, order="C")
    raw_bytes = a.tobytes()
    if a.dtype.kind == "U" and raw_bytes:
        u32 = np.frombuffer(raw_bytes, dtype="<u4")
        if bool(np.any((u32 >= 0xD800) & (u32 <= 0xDFFF))) or bool(np.any(u32 > 0x10FFFF)):
            raise ValueError("sha256_array forbids unpaired UTF-16 surrogates / invalid Unicode scalars in <U arrays.")
    # Preserve platform C-type identity (`dt.char`: distinguishes float64 vs longdouble, int32 vs intc on LLP64)
    # while preserving canonical byteorder equivalence (`>f8` == `<f8` for flat arrays) (`W01-A06-R2-F07`).
    dtype_bytes = f"{le_dt.str}:{orig_char}".encode("ascii")
    shape_bytes = repr(orig_shape).encode("ascii")
    h = hashlib.sha256()
    h.update(b"ARR2")
    h.update(struct.pack("<II", len(dtype_bytes), len(shape_bytes)))
    h.update(dtype_bytes)
    h.update(shape_bytes)
    h.update(raw_bytes)
    return h.hexdigest()


def floats_canonical_sha256(values: Sequence[float]) -> str:
    """Bit-exact IEEE-754 binary64 little-endian SHA-256 (normalizes -0.0 -> +0.0; rejects bool/NaN/Inf)."""
    buf = bytearray()
    for x in values:
        v = _guards_canonical_signed_zero(x)
        buf.extend(struct.pack("<d", v))
    return hashlib.sha256(bytes(buf)).hexdigest()


def _fsync_dir_if_posix(dir_path: Path) -> bool:
    """Fsync parent directory on POSIX filesystems (no-op on Windows where dir fsync is N/A)."""
    if os.name == "nt":
        return False
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
            return True
        finally:
            os.close(fd)
    except OSError:
        return False


@dataclass(frozen=True)
class RootCredential:
    """Immutable audit-plane root credential (never exposed to D_serve or Zone-U proposers)."""

    root_id: str
    secret_key: bytes = field(repr=False)

    def __post_init__(self) -> None:
        rid = _guards_require_utf8_str(self.root_id, "root_id", allow_empty=False, max_bytes=256)
        object.__setattr__(self, "root_id", rid)
        if not isinstance(self.secret_key, (bytes, bytearray, memoryview)):
            raise TypeError(f"secret_key must be bytes-like, got {type(self.secret_key).__name__}.")
        raw_key = bytes(self.secret_key)
        if len(raw_key) < 32:
            raise ValueError(f"RootCredential secret_key must be >= 32 bytes (got {len(raw_key)} bytes).")
        if len(set(raw_key)) < 2:
            raise ValueError("RootCredential secret_key must not be degenerate constant/all-zero bytes.")
        object.__setattr__(self, "secret_key", raw_key)

    @classmethod
    def generate(cls, root_id: str = "jubilee-root-v1") -> "RootCredential":
        rid = _guards_require_utf8_str(root_id, "root_id", allow_empty=False, max_bytes=256)
        return cls(root_id=rid, secret_key=secrets.token_bytes(32))

    @classmethod
    def from_seed(cls, seed_material: bytes, root_id: str = "jubilee-root-v1") -> "RootCredential":
        rid = _guards_require_utf8_str(root_id, "root_id", allow_empty=False, max_bytes=256)
        if not isinstance(seed_material, (bytes, bytearray, memoryview)):
            raise TypeError(f"seed_material must be bytes-like, got {type(seed_material).__name__}.")
        raw_seed = bytes(seed_material)
        if len(raw_seed) < 8:
            raise ValueError(f"RootCredential seed_material must be >= 8 bytes (got {len(raw_seed)} bytes).")
        if len(set(raw_seed)) < 2:
            raise ValueError("RootCredential seed_material must not be degenerate constant/all-zero bytes.")
        key = hashlib.sha256(_pack_canonical_fields(b"jubilee_ai:root_key:v2", rid, raw_seed)).digest()
        return cls(root_id=rid, secret_key=key)

    def _derive_domain_key(self, domain: bytes) -> bytes:
        """HKDF-style root_id- and domain-separated 256-bit subkey."""
        if not isinstance(domain, (bytes, bytearray, memoryview)):
            raise TypeError("domain must be bytes-like.")
        return hmac.new(
            self.secret_key,
            _pack_canonical_fields(b"jubilee_ai:kdf:v3", self.root_id, bytes(domain)),
            hashlib.sha256,
        ).digest()

    def public_key_fingerprint(self) -> str:
        """Non-secret HMAC commitment to `(root_id, secret_key)` with length-prefixed framing."""
        key = self._derive_domain_key(b"pub_fingerprint")
        msg = _pack_canonical_fields("pub:v2", self.root_id)
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def issue_consent_token(self, scope: str, payload_sha256: str) -> str:
        """Sign an irreversible-operation consent token bound to `(scope, payload_sha256)`."""
        s = _guards_require_utf8_str(scope, "scope", allow_empty=False)
        p = _guards_require_utf8_str(payload_sha256, "payload_sha256", allow_empty=False)
        key = self._derive_domain_key(b"consent")
        msg = _pack_canonical_fields("consent:v2", self.root_id, s, p)
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def verify_consent_token(self, scope: str, payload_sha256: str, token: Optional[str]) -> bool:
        """Fail-closed constant-time verification of a consent token (never raises on bad input)."""
        if not _is_valid_hex_str(token, expected_len=64):
            return False
        try:
            expected = self.issue_consent_token(scope, payload_sha256)
        except (TypeError, ValueError):
            return False
        return _safe_compare_hex(expected, token, expected_len=64)

    def derive_vrf_seed(
        self,
        candidate_sha256: str,
        slot_index: int,
        branch_id: int,
        *,
        domain_tag: str = "default",
    ) -> bytes:
        """Blinded HMAC-SHA256 VRF digest bound to `(domain_tag, candidate_sha256, slot_index, branch_id)`."""
        cand = _guards_require_utf8_str(candidate_sha256, "candidate_sha256", allow_empty=False)
        dtag = _guards_require_utf8_str(domain_tag, "domain_tag", allow_empty=False)
        slot_i = _require_strict_int(slot_index, "slot_index", min_value=0)
        branch_i = _require_strict_int(branch_id, "branch_id", min_value=0)
        key = self._derive_domain_key(b"vrf")
        msg = _pack_canonical_fields(
            "vrf:v2",
            self.root_id,
            dtag,
            cand,
            str(slot_i),
            str(branch_i),
        )
        return hmac.new(key, msg, hashlib.sha256).digest()

    def sign_receipt_payload(self, canonical_payload_sha256: str) -> str:
        """Emit an HMAC-SHA256 signature over a canonical audit receipt digest."""
        digest_s = _guards_require_utf8_str(canonical_payload_sha256, "canonical_payload_sha256", allow_empty=False)
        key = self._derive_domain_key(b"receipt")
        msg = _pack_canonical_fields("receipt:v2", self.root_id, digest_s)
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def verify_receipt_signature(self, canonical_payload_sha256: str, signature: Optional[str]) -> bool:
        """Fail-closed constant-time verification of a receipt HMAC-SHA256 signature."""
        if not _is_valid_hex_str(signature, expected_len=64):
            return False
        try:
            expected = self.sign_receipt_payload(canonical_payload_sha256)
        except (TypeError, ValueError):
            return False
        return _safe_compare_hex(expected, signature, expected_len=64)

    def _ed25519_seed(self) -> bytes:
        """Derive a deterministic root_id- and domain-separated 32-byte RFC 8032 Ed25519 signing seed."""
        return self._derive_domain_key(b"ed25519_receipt_v1")

    def ed25519_public_key_hex(self) -> str:
        """Public 32-byte (64-hex) RFC 8032 Ed25519 verification key for offline third-party receipt audits."""
        return ed25519_public_key(self._ed25519_seed()).hex()

    def sign_receipt_ed25519(self, canonical_payload_sha256: str) -> str:
        """Emit an asymmetric RFC 8032 Ed25519 signature (128-hex) over a canonical receipt digest."""
        digest_s = _guards_require_utf8_str(canonical_payload_sha256, "canonical_payload_sha256", allow_empty=False)
        msg = _pack_canonical_fields(b"receipt_ed25519:v1", self.root_id, digest_s)
        return ed25519_sign(self._ed25519_seed(), msg).hex()

    @staticmethod
    def verify_receipt_ed25519(
        canonical_payload_sha256: str,
        signature_hex: Optional[str],
        public_key_hex: Optional[str],
        *,
        root_id: str = "jubilee-root-v1",
    ) -> bool:
        """Offline third-party RFC 8032 Ed25519 verification requiring ZERO secret key material."""
        if not _is_valid_hex_str(signature_hex, expected_len=128) or not _is_valid_hex_str(
            public_key_hex, expected_len=64
        ):
            return False
        try:
            digest_s = _guards_require_utf8_str(canonical_payload_sha256, "canonical_payload_sha256", allow_empty=False)
            rid = _guards_require_utf8_str(root_id, "root_id", allow_empty=False)
            pub_b = bytes.fromhex(str(public_key_hex))
            sig_b = bytes.fromhex(str(signature_hex))
            if not ed25519_is_valid_public_key(pub_b):
                return False
            msg = _pack_canonical_fields(b"receipt_ed25519:v1", rid, digest_s)
        except (TypeError, ValueError):
            return False
        return ed25519_verify(pub_b, msg, sig_b)

    def sign_event_hash(self, entry_hash: str) -> str:
        """Emit a root-keyed HMAC-SHA256 authenticator over a single `LedgerEvent.entry_hash`."""
        eh = _guards_require_utf8_str(entry_hash, "entry_hash", allow_empty=False)
        key = self._derive_domain_key(b"ledger_event")
        msg = _pack_canonical_fields("ledger_event:v1", self.root_id, eh)
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def verify_event_mac(self, entry_hash: str, mac: Optional[str]) -> bool:
        """Fail-closed constant-time verification of a `LedgerEvent` HMAC authenticator."""
        if not _is_valid_hex_str(mac, expected_len=64):
            return False
        try:
            expected = self.sign_event_hash(entry_hash)
        except (TypeError, ValueError):
            return False
        return _safe_compare_hex(expected, mac, expected_len=64)

    def sign_domain_state(self, domain: str, canonical_state_bytes: bytes) -> str:
        """Emit a schema-domain-separated HMAC-SHA256 authenticator over persisted state bytes."""
        dom = _guards_require_utf8_str(domain, "domain", allow_empty=False)
        if not isinstance(canonical_state_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"canonical_state_bytes must be bytes-like, got {type(canonical_state_bytes).__name__}."
            )
        raw = bytes(canonical_state_bytes)
        key = self._derive_domain_key(_pack_canonical_fields(b"wal_state:v3", dom))
        msg = _pack_canonical_fields("wal_state:v2", dom, self.root_id, raw)
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def verify_domain_state(self, domain: str, canonical_state_bytes: bytes, mac: Optional[str]) -> bool:
        """Fail-closed constant-time verification of a schema-domain-separated persisted state MAC."""
        if not _is_valid_hex_str(mac, expected_len=64):
            return False
        try:
            expected = self.sign_domain_state(domain, canonical_state_bytes)
        except (TypeError, ValueError):
            return False
        return _safe_compare_hex(expected, mac, expected_len=64)

    def sign_ledger_state(self, canonical_state_bytes: bytes) -> str:
        """Emit a root-keyed HMAC-SHA256 authenticator over `TwoWorldLedger` snapshot bytes."""
        return self.sign_domain_state("ledger_snapshot", canonical_state_bytes)

    def verify_ledger_state(self, canonical_state_bytes: bytes, mac: Optional[str]) -> bool:
        """Constant-time verification of a `TwoWorldLedger` snapshot HMAC authenticator."""
        return self.verify_domain_state("ledger_snapshot", canonical_state_bytes, mac)

    def sign_wal_frame(
        self,
        frame_kind: str,
        schema_domain: str,
        epoch_or_tx: int,
        payload_bytes: bytes,
    ) -> bytes:
        """Emit a 32-byte HMAC-SHA256 trailer authenticating `CATHIMG2` or `CATHWAL2` frames."""
        fk = _guards_require_utf8_str(frame_kind, "frame_kind", allow_empty=False)
        dom = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        ep = _require_strict_int(epoch_or_tx, "epoch_or_tx", min_value=0, max_value=_U64_MAX)
        if not isinstance(payload_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload_bytes must be bytes-like, got {type(payload_bytes).__name__}.")
        key = self._derive_domain_key(_pack_canonical_fields(b"wal_frame:v3", fk, dom))
        msg = _pack_canonical_fields("wal_frame:v2", self.root_id, fk, dom, str(ep), bytes(payload_bytes))
        return hmac.new(key, msg, hashlib.sha256).digest()

    def verify_wal_frame(
        self,
        frame_kind: str,
        schema_domain: str,
        epoch_or_tx: int,
        payload_bytes: bytes,
        mac_bytes: bytes,
    ) -> bool:
        """Fail-closed constant-time verification of a 32-byte WAL frame HMAC trailer."""
        if not isinstance(mac_bytes, (bytes, bytearray, memoryview)):
            return False
        raw_mac = bytes(mac_bytes)
        if len(raw_mac) != 32:
            return False
        try:
            expected = self.sign_wal_frame(frame_kind, schema_domain, epoch_or_tx, payload_bytes)
        except (TypeError, ValueError):
            return False
        return hmac.compare_digest(expected, raw_mac)

    def sign_hwm_anchor(
        self,
        schema_domain: str,
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str,
    ) -> bytes:
        """Emit a 32-byte HMAC-SHA256 authenticator binding `(schema_domain, snapshot_epoch, commit_epoch, tip_digest)`."""
        dom = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        snap_ep = _require_strict_int(snapshot_epoch, "snapshot_epoch", min_value=0, max_value=_U64_MAX)
        comm_ep = _require_strict_int(commit_epoch, "commit_epoch", min_value=0, max_value=_U64_MAX)
        tip = _guards_require_utf8_str(tip_digest, "tip_digest")
        key = self._derive_domain_key(_pack_canonical_fields(b"wal_hwm_anchor:v3", dom))
        msg = _pack_canonical_fields(
            "wal_hwm_anchor:v2",
            self.root_id,
            dom,
            str(snap_ep),
            str(comm_ep),
            tip,
        )
        return hmac.new(key, msg, hashlib.sha256).digest()

    def verify_hwm_anchor(
        self,
        schema_domain: str,
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str,
        mac_bytes: bytes,
    ) -> bool:
        """Fail-closed constant-time verification of a 32-byte `epoch.hwm` anchor MAC."""
        if not isinstance(mac_bytes, (bytes, bytearray, memoryview)):
            return False
        raw_mac = bytes(mac_bytes)
        if len(raw_mac) != 32:
            return False
        try:
            expected = self.sign_hwm_anchor(schema_domain, snapshot_epoch, commit_epoch, tip_digest)
        except (TypeError, ValueError):
            return False
        return hmac.compare_digest(expected, raw_mac)


@dataclass(frozen=True)
class LedgerEvent:
    """Single hash-chained, root-authenticated immutable record in the D_audit append-only log."""

    seq: int
    event_type: str
    skill_id: str
    role_key: Optional[str]
    payload_sha256: str
    prev_hash: str
    entry_hash: str
    metadata: Any = field(default_factory=lambda: types.MappingProxyType({}))
    event_mac: str = ""

    def __post_init__(self) -> None:
        raw_meta = self.metadata
        if raw_meta is None:
            frozen_meta = types.MappingProxyType({})
        elif isinstance(raw_meta, collections.abc.Mapping):
            frozen_meta = _deep_freeze_json(sanitize_for_json(raw_meta))
        else:
            raise ValueError(f"LedgerEvent.metadata must be a mapping, got {type(raw_meta).__name__}.")
        object.__setattr__(self, "metadata", frozen_meta)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": int(self.seq),
            "event_type": self.event_type,
            "skill_id": self.skill_id,
            "role_key": self.role_key,
            "payload_sha256": self.payload_sha256,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "metadata": sanitize_for_json(self.metadata),
            "event_mac": self.event_mac,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LedgerEvent":
        if not isinstance(data, dict):
            raise ValueError(f"LedgerEvent payload must be a dict, got {type(data).__name__}.")
        raw_meta = data.get("metadata")
        if raw_meta is None:
            clean_meta: Dict[str, Any] = {}
        elif isinstance(raw_meta, collections.abc.Mapping):
            clean_meta = sanitize_for_json(raw_meta)
        else:
            raise ValueError(f"LedgerEvent.metadata must be a dict, got {type(raw_meta).__name__}.")
        rk = data.get("role_key")
        return cls(
            seq=_require_strict_int(data.get("seq"), "seq", min_value=0),
            event_type=_guards_require_utf8_str(data.get("event_type"), "event_type", allow_empty=False),
            skill_id=_guards_require_utf8_str(data.get("skill_id"), "skill_id"),
            role_key=None if rk is None else _guards_require_utf8_str(rk, "role_key"),
            payload_sha256=_guards_require_utf8_str(data.get("payload_sha256"), "payload_sha256", allow_empty=False),
            prev_hash=_guards_require_utf8_str(data.get("prev_hash"), "prev_hash", allow_empty=False),
            entry_hash=_guards_require_utf8_str(data.get("entry_hash"), "entry_hash", allow_empty=False),
            metadata=clean_meta,
            event_mac=_guards_require_utf8_str(data.get("event_mac", ""), "event_mac"),
        )

    @staticmethod
    def compute_hash(
        seq: int,
        event_type: str,
        skill_id: str,
        role_key: Optional[str],
        payload_sha256: str,
        prev_hash: str,
        metadata: Dict[str, Any],
    ) -> str:
        body = {
            "seq": _require_strict_int(seq, "seq", min_value=0),
            "event_type": _guards_require_utf8_str(event_type, "event_type", allow_empty=False),
            "skill_id": _guards_require_utf8_str(skill_id, "skill_id"),
            "role_key": None if role_key is None else _guards_require_utf8_str(role_key, "role_key"),
            "payload_sha256": _guards_require_utf8_str(payload_sha256, "payload_sha256", allow_empty=False),
            "prev_hash": _guards_require_utf8_str(prev_hash, "prev_hash", allow_empty=False),
            "metadata": sanitize_for_json(metadata),
        }
        return sha256_bytes(canonical_json_bytes(body))


class CStarTwoPhaseSemilattice:
    """Two-Phase C* Semilattice `(Active, StickyTombstones, RoleOwners, TombstonedRoles, StickyRefused)`.

    Thread-safe, pure historical-claim G-Set CRDT join (`JubileeUnificationM1M5.lean`):
      - Every committed state is an exact self-join fixed point (`S.join(S).to_dict() == S.to_dict()`).
      - `tombstoned_skills`, `graduated_skills`, `tombstoned_roles`, `role_claims`, and
        `refused_history` grow strictly monotonically; `sticky_refused_skills` tracks active
        non-terminal refusals (`refused_history - (tombstoned_skills | graduated_skills)`).
      - Claim-incomplete snapshots are rejected fail-closed in `from_dict` / `validate_invariants`.
    """

    def __init__(self) -> None:
        self._lock: threading.RLock = threading.RLock()
        self.enrolled_ever: Set[str] = set()
        self.active_skills: Set[str] = set()
        self.tombstoned_skills: Set[str] = set()
        self.graduated_skills: Set[str] = set()
        self.role_owners: Dict[str, str] = {}
        self.skill_roles: Dict[str, str] = {}
        self.tombstoned_roles: Set[str] = set()
        self.sticky_refused_skills: Set[str] = set()
        self.refused_history: Set[str] = set()
        self.role_claims: Dict[str, Set[str]] = {}
        self._revision: int = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return int(self._revision)

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            state = dict(self.__dict__)
            state.pop("_lock", None)
            return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        if not hasattr(self, "refused_history"):
            self.refused_history = set(getattr(self, "sticky_refused_skills", ()))
        if not hasattr(self, "_revision"):
            self._revision = 0

    def copy_from_in_place(self, other: "CStarTwoPhaseSemilattice") -> None:
        """Atomically replace all fields of `self` in place without severing shared object identity."""
        if other is self:
            return
        if not isinstance(other, CStarTwoPhaseSemilattice):
            raise TypeError(f"copy_from_in_place expects CStarTwoPhaseSemilattice, got {type(other).__name__}.")
        first, second = (self, other) if id(self) <= id(other) else (other, self)
        with first._lock:
            with second._lock:
                self.enrolled_ever = set(other.enrolled_ever)
                self.active_skills = set(other.active_skills)
                self.tombstoned_skills = set(other.tombstoned_skills)
                self.graduated_skills = set(other.graduated_skills)
                self.role_owners = dict(other.role_owners)
                self.skill_roles = dict(other.skill_roles)
                self.tombstoned_roles = set(other.tombstoned_roles)
                self.sticky_refused_skills = set(other.sticky_refused_skills)
                self.refused_history = set(other.refused_history)
                self.role_claims = {k: set(v) for k, v in other.role_claims.items()}
                self._revision = max(int(self._revision), int(other._revision)) + 1

    def precheck_new_enrollment(self, skill_id: str, role_key: Optional[str] = None) -> Tuple[bool, str]:
        """Strictly read-only atomic pre-check for NEW skill enrollment (rejects already-active IDs & role conflicts)."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        rk = None if role_key is None else _guards_require_utf8_str(role_key, "role_key", allow_empty=False)
        role = rk if rk is not None else f"skill_role:{sid}"
        with self._lock:
            if sid in self.tombstoned_skills:
                return False, "REJECT_TOMBSTONED_SKILL"
            if sid in self.graduated_skills:
                return False, "REJECT_ALREADY_GRADUATED_SKILL"
            if sid in self.sticky_refused_skills or sid in self.refused_history:
                return False, "REJECT_STICKY_REFUSED_DECOY"
            if sid in self.active_skills:
                return False, "REJECT_ALREADY_ACTIVE"
            if sid in self.enrolled_ever:
                return False, "REJECT_STICKY_REFUSED_DECOY"
            if self._is_role_tombstoned_locked(role):
                return False, "REJECT_TOMBSTONED_ROLE"
            owner = self.role_owners.get(role)
            if (owner is not None and owner != sid) or self._has_competing_historical_claim_locked(role, sid):
                return False, "REJECT_ROLE_CONFLICT_STICKY"
            return True, "ALLOWED"

    def snapshot_live_roles(self) -> Tuple[int, FrozenSet[str], Dict[str, str]]:
        """Atomically capture `(revision, live_skill_ids, live_skill_to_role_map)` under `self._lock`."""
        with self._lock:
            live = frozenset(
                self.active_skills
                - self.tombstoned_skills
                - self.sticky_refused_skills
                - self.refused_history
                - self.graduated_skills
            )
            roles = {sid: self.skill_roles[sid] for sid in live if sid in self.skill_roles}
            return int(self._revision), live, roles

    def get_role_owner(self, role_key: str) -> Optional[str]:
        with self._lock:
            return self.role_owners.get(role_key)

    def _is_role_tombstoned_locked(self, role_key: str) -> bool:
        """Pure derived role-tombstone predicate preserving G-Set CRDT 3-replica associativity & monotonicity (`W5-02-S05-F01`).

        A role is tombstoned iff it was explicitly tombstoned OR ANY skill that ever claimed it
        (`role_claims[role]`) has been tombstoned or graduated, without mutating `tombstoned_roles` during `join()`.
        """
        if role_key in self.tombstoned_roles:
            return True
        claims = self.role_claims.get(role_key)
        if claims and (claims & (self.tombstoned_skills | self.graduated_skills)):
            return True
        return False

    def is_role_tombstoned(self, role_key: str) -> bool:
        with self._lock:
            return self._is_role_tombstoned_locked(role_key)

    def _has_competing_historical_claim_locked(self, role: str, skill_id: str) -> bool:
        claims = self.role_claims.get(role)
        if not claims:
            return False
        return any(cid != skill_id for cid in claims)

    def check_sticky_guard(self, skill_id: str, role_key: Optional[str] = None) -> Tuple[bool, str]:
        """Strictly read-only C* sticky guard (`F1.3`: zero state mutation, checks full historical claims)."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        rk = None if role_key is None else _guards_require_utf8_str(role_key, "role_key", allow_empty=False)
        with self._lock:
            if sid in self.tombstoned_skills:
                return False, "REJECT_TOMBSTONED_SKILL"
            if sid in self.graduated_skills:
                return False, "REJECT_ALREADY_GRADUATED_SKILL"
            if sid in self.sticky_refused_skills or sid in self.refused_history:
                return False, "REJECT_STICKY_REFUSED_DECOY"
            if sid in self.active_skills:
                active_role = self.skill_roles.get(sid)
                if rk is None or rk == active_role:
                    return True, "ALLOWED"
                if self._is_role_tombstoned_locked(rk):
                    return False, "REJECT_TOMBSTONED_ROLE"
                owner_alt = self.role_owners.get(rk)
                if (owner_alt is not None and owner_alt != sid) or self._has_competing_historical_claim_locked(rk, sid):
                    return False, "REJECT_ROLE_CONFLICT_STICKY"
                return True, "ALLOWED"
            role = rk if rk is not None else f"skill_role:{sid}"
            if self._is_role_tombstoned_locked(role):
                return False, "REJECT_TOMBSTONED_ROLE"
            owner = self.role_owners.get(role)
            if (owner is not None and owner != sid) or self._has_competing_historical_claim_locked(role, sid):
                return False, "REJECT_ROLE_CONFLICT_STICKY"
            return True, "ALLOWED"

    def enroll(self, skill_id: str, role_key: Optional[str] = None) -> Tuple[bool, str]:
        """Attempt chronological enrollment under C* sticky-tombstone & historical-claim rules."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        rk = None if role_key is None else _guards_require_utf8_str(role_key, "role_key", allow_empty=False)
        role = rk if rk is not None else f"skill_role:{sid}"
        with self._lock:
            if sid in self.tombstoned_skills:
                return False, "REJECT_TOMBSTONED_SKILL"
            if sid in self.graduated_skills:
                return False, "REJECT_ALREADY_GRADUATED_SKILL"
            if sid in self.sticky_refused_skills or sid in self.refused_history:
                return False, "REJECT_STICKY_REFUSED_DECOY"
            if sid in self.active_skills:
                return False, "REJECT_ALREADY_ACTIVE"
            if sid in self.enrolled_ever:
                self.refused_history.add(sid)
                self.sticky_refused_skills.add(sid)
                self._revision += 1
                return False, "REJECT_STICKY_REFUSED_DECOY"
            if self._is_role_tombstoned_locked(role):
                self.refused_history.add(sid)
                self.sticky_refused_skills.add(sid)
                self._revision += 1
                return False, "REJECT_TOMBSTONED_ROLE"
            owner = self.role_owners.get(role)
            if (owner is not None and owner != sid) or self._has_competing_historical_claim_locked(role, sid):
                self.refused_history.add(sid)
                self.sticky_refused_skills.add(sid)
                self._revision += 1
                return False, "REJECT_ROLE_CONFLICT_STICKY"

            self.enrolled_ever.add(sid)
            self.active_skills.add(sid)
            self.role_owners[role] = sid
            self.skill_roles[sid] = role
            self.role_claims.setdefault(role, set()).add(sid)
            self._revision += 1
            return True, "ADMITTED"

    def excise(self, skill_id: str) -> bool:
        """Permanently excise `skill_id` and tombstone its skill ID plus every role it claimed (if any).

        Never tombstones an unowned synthetic `skill_role:{ghost}` for a never-enrolled skill (`F1.2`).
        Retires any displaced active peer sharing a tombstoned role into `sticky_refused_skills` so
        `validate_invariants()` and self-join idempotence hold unconditionally (`W5-02-S05-F01`).
        """
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._lock:
            was_active = sid in self.active_skills
            self.tombstoned_skills.add(sid)
            self.sticky_refused_skills.discard(sid)
            self.active_skills.discard(sid)
            affected_roles: Set[str] = set()
            role = self.skill_roles.pop(sid, None)
            if role is not None:
                affected_roles.add(role)
            for rk, claims in self.role_claims.items():
                if sid in claims:
                    affected_roles.add(rk)
            for rk in affected_roles:
                self.tombstoned_roles.add(rk)
                self.role_owners.pop(rk, None)
                for other_sid in self.role_claims.get(rk, ()):
                    if other_sid == sid:
                        continue
                    if other_sid in self.active_skills:
                        self.active_skills.discard(other_sid)
                        other_role = self.skill_roles.pop(other_sid, None)
                        if other_role is not None and self.role_owners.get(other_role) == other_sid:
                            del self.role_owners[other_role]
                    if other_sid not in self.tombstoned_skills and other_sid not in self.graduated_skills:
                        self.sticky_refused_skills.add(other_sid)
            self._revision += 1
            return was_active

    def graduate_to_class_w(self, skill_id: str) -> bool:
        """Retire a root-consented mature skill from active revocable C* table into Class-W."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._lock:
            was_active = sid in self.active_skills
            self.graduated_skills.add(sid)
            self.sticky_refused_skills.discard(sid)
            self.active_skills.discard(sid)
            affected_roles: Set[str] = set()
            role = self.skill_roles.pop(sid, None)
            if role is not None:
                affected_roles.add(role)
            for rk, claims in self.role_claims.items():
                if sid in claims:
                    affected_roles.add(rk)
            for rk in affected_roles:
                self.tombstoned_roles.add(rk)
                self.role_owners.pop(rk, None)
                for other_sid in self.role_claims.get(rk, ()):
                    if other_sid == sid:
                        continue
                    if other_sid in self.active_skills:
                        self.active_skills.discard(other_sid)
                        other_role = self.skill_roles.pop(other_sid, None)
                        if other_role is not None and self.role_owners.get(other_role) == other_sid:
                            del self.role_owners[other_role]
                    if other_sid not in self.tombstoned_skills and other_sid not in self.graduated_skills:
                        self.sticky_refused_skills.add(other_sid)
            self._revision += 1
            return was_active

    def is_live(self, skill_id: str) -> bool:
        with self._lock:
            return (
                skill_id in self.active_skills
                and skill_id not in self.tombstoned_skills
                and skill_id not in self.sticky_refused_skills
                and skill_id not in self.refused_history
                and skill_id not in self.graduated_skills
            )

    def project_to_serve(self) -> FrozenSet[str]:
        """Projection `pi : D_audit ->> D_serve` exposing ONLY live surviving skill IDs."""
        with self._lock:
            return frozenset(
                self.active_skills
                - self.tombstoned_skills
                - self.sticky_refused_skills
                - self.refused_history
                - self.graduated_skills
            )

    def join(self, other: "CStarTwoPhaseSemilattice") -> "CStarTwoPhaseSemilattice":
        """Idempotent, commutative, unconditionally 3-replica associative remove-wins G-Set CRDT join."""
        if not isinstance(other, CStarTwoPhaseSemilattice):
            raise TypeError(f"CStarTwoPhaseSemilattice.join expects CStarTwoPhaseSemilattice, got {type(other).__name__}.")
        # Deterministic lock ordering by object id avoids AB-BA deadlock across concurrent joins
        first, second = (self, other) if id(self) <= id(other) else (other, self)
        with first._lock:
            with second._lock:
                out = CStarTwoPhaseSemilattice()
                # Pure G-Set union: ALL 6 authoritative history sets combine strictly by set union!
                # Every derived serving/refusal view is computed purely from these 6 G-Sets,
                # making join() unconditionally idempotent, commutative, and associative.
                out.enrolled_ever = self.enrolled_ever | other.enrolled_ever
                out.tombstoned_skills = self.tombstoned_skills | other.tombstoned_skills
                out.graduated_skills = self.graduated_skills | other.graduated_skills
                out.tombstoned_roles = self.tombstoned_roles | other.tombstoned_roles
                out.refused_history = self.refused_history | other.refused_history

                merged_claims: Dict[str, Set[str]] = {}
                for src in (self, other):
                    for role_k, sids in src.role_claims.items():
                        merged_claims.setdefault(role_k, set()).update(sids)
                    for sid_k, role_k in src.skill_roles.items():
                        merged_claims.setdefault(role_k, set()).add(sid_k)
                out.role_claims = {r: set(sids) for r, sids in merged_claims.items() if sids}

                sid_to_roles: Dict[str, Set[str]] = {}
                for role_k, sids in out.role_claims.items():
                    for sid_k in sids:
                        sid_to_roles.setdefault(sid_k, set()).add(role_k)

                dead_skills = out.tombstoned_skills | out.graduated_skills
                role_winner: Dict[str, str] = {r: min(sids) for r, sids in out.role_claims.items()}
                # Derive effective dead roles monotonically from the 6 G-Sets via G-Set intersection
                # (never mutating `out.tombstoned_roles`!) so join() stays unconditionally associative
                # while guaranteeing zero derived-role resurrection (`W5-02-S05-F01`).
                effective_dead_roles: Set[str] = set(out.tombstoned_roles)
                for role_k, sids in out.role_claims.items():
                    if sids & dead_skills:
                        effective_dead_roles.add(role_k)
                derived_refused: Set[str] = set(out.refused_history)
                for role_k, sids in out.role_claims.items():
                    winner = role_winner[role_k]
                    role_dead = role_k in effective_dead_roles
                    for sid_k in sids:
                        if sid_k != winner or role_dead:
                            derived_refused.add(sid_k)

                blocked_now = dead_skills | derived_refused
                merged_roles: Dict[str, str] = {}
                for sid in sorted(out.enrolled_ever):
                    if sid in blocked_now:
                        continue
                    cand_roles = sorted(sid_to_roles.get(sid, ()))
                    if not cand_roles:
                        derived_refused.add(sid)
                        continue
                    role = cand_roles[0]
                    if role in effective_dead_roles:
                        derived_refused.add(sid)
                        continue
                    if role not in merged_roles:
                        merged_roles[role] = sid
                        out.active_skills.add(sid)
                        out.skill_roles[sid] = role
                        out.role_owners[role] = sid
                    else:
                        derived_refused.add(sid)

                out.sticky_refused_skills = derived_refused - dead_skills
                return out

    @classmethod
    def replay_from_history(
        cls,
        ops: Sequence[Tuple[str, str, Optional[str]]],
    ) -> "CStarTwoPhaseSemilattice":
        """Chronological replay of `('enroll'|'excise'|'graduate', skill_id, role_key)` events."""
        bank = cls()
        for op, sid, role in ops:
            if op == "enroll":
                bank.enroll(sid, role_key=role)
            elif op == "excise":
                bank.excise(sid)
            elif op == "graduate":
                bank.graduate_to_class_w(sid)
            else:
                raise ValueError(f"Unknown C* operation: {op!r}")
        return bank

    def serve_digest(self) -> str:
        """Canonical D_serve digest (strictly invariant to tombstones & enrollment order)."""
        return sha256_bytes(canonical_json_bytes({"live_skills": sorted(self.project_to_serve())}))

    def audit_digest(self) -> str:
        """Canonical D_audit digest (includes sticky tombstones, roles, and refused decoys)."""
        return sha256_bytes(canonical_json_bytes(self.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enrolled_ever": sorted(self.enrolled_ever),
                "active_skills": sorted(self.active_skills),
                "tombstoned_skills": sorted(self.tombstoned_skills),
                "graduated_skills": sorted(self.graduated_skills),
                "role_owners": {k: self.role_owners[k] for k in sorted(self.role_owners)},
                "skill_roles": {k: self.skill_roles[k] for k in sorted(self.skill_roles)},
                "tombstoned_roles": sorted(self.tombstoned_roles),
                "sticky_refused_skills": sorted(self.sticky_refused_skills),
                "refused_history": sorted(self.refused_history),
                "role_claims": {
                    k: sorted(self.role_claims[k]) for k in sorted(self.role_claims) if self.role_claims[k]
                },
            }

    def validate_invariants(self) -> bool:
        """Verify internal C* structural & historical-claim invariants (fail closed on malformed dicts)."""
        with self._lock:
            dead = self.tombstoned_skills | self.graduated_skills
            if not self.active_skills.issubset(self.enrolled_ever):
                return False
            if self.active_skills & (dead | self.sticky_refused_skills | self.refused_history):
                return False
            if self.sticky_refused_skills & dead:
                return False
            # Every enrolled skill must be accounted for as active, tombstoned, graduated, or refused!
            accounted = self.active_skills | dead | self.sticky_refused_skills | self.refused_history
            if not self.enrolled_ever.issubset(accounted):
                return False
            if set(self.skill_roles.keys()) != self.active_skills:
                return False
            if set(self.role_owners.values()) != self.active_skills:
                return False
            if len(self.role_owners) != len(self.skill_roles):
                return False
            for sid, role in self.skill_roles.items():
                if role in self.tombstoned_roles or self.role_owners.get(role) != sid:
                    return False
                claims = self.role_claims.get(role)
                if not claims or sid not in claims or min(claims) != sid or (claims & dead):
                    return False
            for role_k, claims in self.role_claims.items():
                if (role_k in self.tombstoned_roles or (claims & dead)) and (claims & self.active_skills):
                    return False
            return True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CStarTwoPhaseSemilattice":
        if not isinstance(data, dict):
            raise ValueError(f"CStarTwoPhaseSemilattice payload must be a dict, got {type(data).__name__}.")
        obj = cls()
        obj.enrolled_ever = set(_guards_require_utf8_str(x, "enrolled_ever", allow_empty=False) for x in data.get("enrolled_ever", ()))
        obj.active_skills = set(_guards_require_utf8_str(x, "active_skills", allow_empty=False) for x in data.get("active_skills", ()))
        obj.tombstoned_skills = set(_guards_require_utf8_str(x, "tombstoned_skills", allow_empty=False) for x in data.get("tombstoned_skills", ()))
        obj.graduated_skills = set(_guards_require_utf8_str(x, "graduated_skills", allow_empty=False) for x in data.get("graduated_skills", ()))
        obj.role_owners = {
            _guards_require_utf8_str(k, "role_owners.k", allow_empty=False): _guards_require_utf8_str(
                v, "role_owners.v", allow_empty=False
            )
            for k, v in (data.get("role_owners") or {}).items()
        }
        obj.skill_roles = {
            _guards_require_utf8_str(k, "skill_roles.k", allow_empty=False): _guards_require_utf8_str(
                v, "skill_roles.v", allow_empty=False
            )
            for k, v in (data.get("skill_roles") or {}).items()
        }
        obj.tombstoned_roles = set(_guards_require_utf8_str(x, "tombstoned_roles", allow_empty=False) for x in data.get("tombstoned_roles", ()))
        obj.sticky_refused_skills = set(
            _guards_require_utf8_str(x, "sticky_refused_skills", allow_empty=False)
            for x in data.get("sticky_refused_skills", ())
        )
        raw_ref_hist = data.get("refused_history")
        if raw_ref_hist is None:
            # Legacy schema without explicit refused_history: isolate migration strictly to absent key.
            obj.refused_history = set(obj.sticky_refused_skills)
        else:
            # Preserve explicit refused_history verbatim — NEVER promote derived losers into refused_history!
            obj.refused_history = set(
                _guards_require_utf8_str(x, "refused_history", allow_empty=False) for x in raw_ref_hist
            )
        raw_claims = data.get("role_claims")
        if isinstance(raw_claims, dict):
            obj.role_claims = {
                _guards_require_utf8_str(k, "role_claims.k", allow_empty=False): set(
                    _guards_require_utf8_str(s, "role_claims.v", allow_empty=False) for s in v
                )
                for k, v in raw_claims.items()
                if v
            }
        else:
            obj.role_claims = {}
        for sid_k, role_k in obj.skill_roles.items():
            obj.role_claims.setdefault(role_k, set()).add(sid_k)
        if not obj.validate_invariants():
            raise ValueError("CStarTwoPhaseSemilattice deserialization violated structural invariants.")
        return obj

    def project_serve_clone(self) -> "CStarTwoPhaseSemilattice":
        """Build a clean D_serve-only clone containing ONLY live skills (zero D_audit tombstones)."""
        with self._lock:
            clean = CStarTwoPhaseSemilattice()
            for sid in sorted(self.project_to_serve()):
                role = self.skill_roles.get(sid, f"skill_role:{sid}")
                clean.enrolled_ever.add(sid)
                clean.active_skills.add(sid)
                clean.skill_roles[sid] = role
                clean.role_owners[role] = sid
                clean.role_claims[role] = {sid}
            return clean


@dataclass
class HomeostaticFuelAccount:
    """Three-verb livelock-free homeostatic account (`HAcct` — bounded rescue/promotion fuel)."""

    capacity: int
    eta: int = 1
    high_water: int = 0
    depth: int = 0
    rescue_fuel: int = 3

    def _validate_state(self) -> Tuple[int, int, int, int, int]:
        cap = _require_strict_int(self.capacity, "capacity", min_value=0)
        eta = _require_strict_int(self.eta, "eta", min_value=1)
        hw = _require_strict_int(self.high_water, "high_water", min_value=0, max_value=cap)
        dep = _require_strict_int(self.depth, "depth", min_value=0)
        rf = _require_strict_int(self.rescue_fuel, "rescue_fuel", min_value=0)
        return cap, eta, hw, dep, rf

    def __post_init__(self) -> None:
        cap, eta, hw, dep, rf = self._validate_state()
        self.capacity = cap
        self.eta = eta
        self.high_water = hw
        self.depth = dep
        self.rescue_fuel = rf

    def fuel(self) -> int:
        cap, _eta, hw, dep, rf = self._validate_state()
        return 2 * (cap - hw) + dep + rf

    def promote(self, new_high_water: int) -> int:
        cap, eta_int, hw, dep, rf = self._validate_state()
        v = _require_strict_int(new_high_water, "new_high_water")
        if v < hw + eta_int or v > cap:
            raise ValueError(
                f"promote requires high_water + eta ({hw + eta_int}) <= v <= capacity ({cap})."
            )
        prev = 2 * (cap - hw) + dep + rf
        next_fuel = 2 * (cap - v) + (dep + 1) + rf
        if not (0 <= next_fuel < prev):
            raise RuntimeError(
                f"HomeostaticFuelAccount monotonic fuel invariant violated on promote ({next_fuel} not in [0, {prev}))."
            )
        self.high_water = v
        self.depth = dep + 1
        return next_fuel

    def rollback(self) -> int:
        cap, _eta, hw, dep, rf = self._validate_state()
        if dep <= 0:
            raise ValueError("Cannot rollback when promotion depth is 0.")
        prev = 2 * (cap - hw) + dep + rf
        next_fuel = 2 * (cap - hw) + (dep - 1) + rf
        if not (0 <= next_fuel < prev):
            raise RuntimeError(
                f"HomeostaticFuelAccount monotonic fuel invariant violated on rollback ({next_fuel} not in [0, {prev}))."
            )
        self.depth = dep - 1
        return next_fuel

    def resuscitate(self) -> int:
        cap, _eta, hw, dep, rf = self._validate_state()
        if rf <= 0:
            raise ValueError("Rescue fuel exhausted.")
        prev = 2 * (cap - hw) + dep + rf
        next_fuel = 2 * (cap - hw) + dep + (rf - 1)
        if not (0 <= next_fuel < prev):
            raise RuntimeError(
                f"HomeostaticFuelAccount monotonic fuel invariant violated on resuscitate ({next_fuel} not in [0, {prev}))."
            )
        self.rescue_fuel = rf - 1
        return next_fuel


class AtomicWALStore:
    """Crash-safe, thread-safe, interprocess-locked atomic WAL + snapshot store (Experiment C.6).

    When `root_credential` is provided, authenticates EVERY `state.bin` (`CATHIMG2`),
    `wal.log` (`CATHWAL2`), and `epoch.hwm` (`CATHHWM2`) frame with domain-separated
    `RootCredential` HMAC-SHA256 trailers, validates caller invariants via `pre_apply_validator`
    strictly before promoting `state.bin`, and durably seals `epoch.hwm` forward before unlinking
    `wal.log`.
    """

    def __init__(
        self,
        work_dir: Path | str,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
    ) -> None:
        raw_path = Path(work_dir)
        self.work_dir = Path(_canonical_dir_key(raw_path))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work_dir / "state.bin"
        self.state_tmp = self.work_dir / "state.tmp"
        self.wal_path = self.work_dir / "wal.log"
        self.wal_tmp = self.work_dir / "wal.tmp"
        self.hwm_path = self.work_dir / "epoch.hwm"
        self.hwm_tmp = self.work_dir / "epoch.hwm.tmp"
        self.delta_path = self.work_dir / "events.wal"
        self.root_credential: Optional[RootCredential] = root_credential
        self.schema_domain: str = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        if len(self.schema_domain.encode("utf-8")) > 65535:
            raise ValueError("schema_domain UTF-8 byte length exceeds uint16 header limit (65535).")
        self.external_anchor: Optional[ExternalAnchorBackend] = external_anchor
        # Fail closed by default whenever an external monotonic anchor is attached (`W1-11-S06-F04`)
        self.fail_closed_on_missing_anchor: bool = (
            (external_anchor is not None)
            if fail_closed_on_missing_anchor is None
            else bool(fail_closed_on_missing_anchor)
        )
        self._store_key: str = f"{_canonical_dir_key(self.work_dir)}::{self.schema_domain}"
        self._lock: threading.RLock = _get_wal_dir_lock(self.work_dir)
        self._last_recovery_corrupt: bool = False
        self._last_hwm_anchor: Optional[Tuple[int, int, str]] = None
        # Verified O(1) tail checkpoint for steady-state CATHDEL1 appends (`W1-10-S03-F07`, `W2-07-S04-F02`):
        # (st_dev, st_ino, file_size, st_mtime_ns, st_ctime_ns, head64_sha, last_frame_off, last_frame_len, last_seq, last_tx_id, last_frame_sha)
        self._delta_tail_cache: Optional[Tuple[int, int, int, int, int, str, int, int, int, int, str]] = None

    @contextlib.contextmanager
    def _exclusive_store_lock(self) -> Iterator[None]:
        with self._lock:
            with _interprocess_dir_lock(self.work_dir):
                yield

    @staticmethod
    def encode_delta_frame(seq: int, tx_id: int, payload: bytes) -> bytes:
        """Encode an authenticated incremental event-delta WAL frame (`CATHDEL1`, `O(1)` per event)."""
        s = AtomicWALStore._validate_u64(seq, "seq")
        tx = AtomicWALStore._validate_u64(tx_id, "tx_id")
        raw_payload = AtomicWALStore._validate_bytes_payload(payload, "payload")
        header = DELTA_MAGIC + struct.pack("<QQI", s, tx, len(raw_payload))
        digest = hashlib.sha256(header + raw_payload).digest()
        return header + raw_payload + digest

    @staticmethod
    def _has_later_valid_delta_frame(
        raw: bytes,
        start_search: int,
        *,
        min_seq: Optional[int] = None,
        min_tx: Optional[int] = None,
        require_outer_aligned: bool = False,
    ) -> bool:
        """Return True iff a genuine checksum-valid `CATHDEL1` frame with monotonic `(seq, tx_id)`
        begins at or after `start_search`.

        Bounded by a linear `2 * len(raw)` SHA-256 work budget to prevent `O(N^2)` CPU DoS (`W01-A02-F06`).
        Enforcing monotonic `(min_seq, min_tx)` (or outer stream alignment when frame 0's header is unverified,
        `W5-02-S05-F06`) distinguishes genuine subsequent outer frames (`W2-07-S04-F01`) from nested
        lower-epoch inner `CATHDEL1` batch payloads inside a torn EOF frame (`W2-05-S06-F05`).
        """
        hdr_len = len(DELTA_MAGIC) + 20
        total = len(raw)
        max_hash_budget = max(2 * total, 65536)
        hashed_bytes = 0
        idx = raw.find(DELTA_MAGIC, start_search)
        while idx != -1:
            if idx + hdr_len + 32 <= total:
                s, t, pay_len = struct.unpack("<QQI", raw[idx + len(DELTA_MAGIC) : idx + hdr_len])
                if (min_seq is None or int(s) >= min_seq) and (min_tx is None or int(t) >= min_tx):
                    frame_len = hdr_len + pay_len + 32
                    if idx + frame_len <= total:
                        body_len = hdr_len + pay_len
                        if hashed_bytes + body_len > max_hash_budget:
                            raise ValueError(
                                "WAL_DELTA_CORRUPTED: excessive overlapping magic markers (scan budget exceeded)."
                            )
                        hashed_bytes += body_len
                        body = raw[idx : idx + body_len]
                        stored_sha = raw[idx + body_len : idx + frame_len]
                        if hmac.compare_digest(hashlib.sha256(body).digest(), stored_sha):
                            if not require_outer_aligned:
                                return True
                            nxt_pos = idx + frame_len
                            tail_after = raw[nxt_pos:]
                            if AtomicWALStore._is_torn_magic_tail(tail_after):
                                return True
                            if tail_after.startswith(DELTA_MAGIC) and len(tail_after) >= hdr_len + 32:
                                s2, t2, p2 = struct.unpack("<QQI", raw[nxt_pos + len(DELTA_MAGIC) : nxt_pos + hdr_len])
                                f2_len = hdr_len + p2 + 32
                                if int(s2) > int(s) and int(t2) > int(t) and nxt_pos + f2_len <= total:
                                    b2_len = hdr_len + p2
                                    if hashed_bytes + b2_len <= max_hash_budget:
                                        hashed_bytes += b2_len
                                        if hmac.compare_digest(
                                            hashlib.sha256(raw[nxt_pos : nxt_pos + b2_len]).digest(),
                                            raw[nxt_pos + b2_len : nxt_pos + f2_len],
                                        ):
                                            return True
            idx = raw.find(DELTA_MAGIC, idx + 1)
        return False

    @staticmethod
    def _is_torn_magic_tail(tail: bytes) -> bool:
        """Return True iff `tail` is all-zero padding or a torn `DELTA_MAGIC` prefix (optionally zero-padded)."""
        if not tail:
            return True
        if all(b == 0 for b in tail):
            return True
        mlen = len(DELTA_MAGIC)
        if len(tail) < mlen and DELTA_MAGIC.startswith(tail):
            return True
        # Check prefix of DELTA_MAGIC followed strictly by zero preallocation bytes
        prefix_len = 0
        limit = min(len(tail), mlen - 1)
        while prefix_len < limit and tail[prefix_len] == DELTA_MAGIC[prefix_len]:
            prefix_len += 1
        if prefix_len > 0 and all(b == 0 for b in tail[prefix_len:]):
            return True
        return False

    @staticmethod
    def iter_valid_delta_frames_with_end(raw_bytes: bytes) -> Tuple[List[Tuple[int, int, bytes]], int]:
        """Parse sequential `CATHDEL1` delta frames and return `(frames, valid_end_offset)`.

        Distinguishes mid-log corruption and corrupted magic headers (`W2-07-S04-F01`) from torn
        uncommitted EOF writes, preallocated trailing zero padding, or nested inner `CATHDEL1`
        frames inside a torn EOF batch payload (`W2-05-S06-F05`).
        """
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            raise ValueError("events.wal buffer must be bytes-like.")
        raw = bytes(raw_bytes)
        frames: List[Tuple[int, int, bytes]] = []
        hdr_len = len(DELTA_MAGIC) + 20  # 8B magic + Q seq + Q tx_id + I len
        pos = 0
        total = len(raw)
        while pos < total:
            if raw[pos : pos + len(DELTA_MAGIC)] != DELTA_MAGIC:
                tail_here = raw[pos:]
                if AtomicWALStore._is_torn_magic_tail(tail_here):
                    break
                raise ValueError(f"WAL_DELTA_CORRUPTED: invalid magic at offset {pos}.")
            rem = total - pos
            if rem < hdr_len + 32:
                break
            seq, tx_id, pay_len = struct.unpack("<QQI", raw[pos + len(DELTA_MAGIC) : pos + hdr_len])
            frame_len = hdr_len + pay_len + 32
            min_s: Optional[int] = None
            min_t: Optional[int] = None
            req_outer = False
            if frames:
                last_seq, last_tx, _ = frames[-1]
                if int(seq) == last_seq + 1 and int(tx_id) == last_tx + 1:
                    min_s, min_t = int(seq) + 1, int(tx_id) + 1
                else:
                    min_s, min_t = last_seq + 1, last_tx + 1
            else:
                # Frame 0 header is unauthenticated: do not trust its seq/tx_id to suppress intact frame 1 (`W5-02-S05-F06`)
                req_outer = True
            if pos + frame_len > total:
                if AtomicWALStore._has_later_valid_delta_frame(
                    raw, pos + len(DELTA_MAGIC), min_seq=min_s, min_tx=min_t, require_outer_aligned=req_outer
                ):
                    raise ValueError(
                        f"WAL_DELTA_CORRUPTED: mid-log length corruption at offset {pos} (pay_len={pay_len})."
                    )
                break
            body = raw[pos : pos + hdr_len + pay_len]
            stored_sha = raw[pos + hdr_len + pay_len : pos + frame_len]
            if not hmac.compare_digest(hashlib.sha256(body).digest(), stored_sha):
                if AtomicWALStore._has_later_valid_delta_frame(
                    raw, pos + len(DELTA_MAGIC), min_seq=min_s, min_tx=min_t, require_outer_aligned=req_outer
                ):
                    raise ValueError(
                        f"WAL_DELTA_CORRUPTED: checksum mismatch with intact subsequent frame at offset {pos}."
                    )
                tail_after = raw[pos + frame_len :]
                # Torn final frame (or final frame followed solely by zero preallocation padding) -> EOF stop!
                if not tail_after or all(b == 0 for b in tail_after):
                    break
                raise ValueError(f"WAL_DELTA_CORRUPTED: checksum mismatch at non-tail frame offset {pos}.")
            frames.append((int(seq), int(tx_id), raw[pos + hdr_len : pos + hdr_len + pay_len]))
            pos += frame_len
        return frames, pos

    @staticmethod
    def iter_valid_delta_frames(raw_bytes: bytes) -> List[Tuple[int, int, bytes]]:
        """Parse sequential `CATHDEL1` delta frames, discarding an incomplete EOF crash tail."""
        frames, _ = AtomicWALStore.iter_valid_delta_frames_with_end(raw_bytes)
        return frames

    def append_delta_frame(
        self,
        seq: int,
        tx_id: int,
        payload: bytes,
        *,
        snapshot_epoch: Optional[int] = None,
        tip_digest: str = "",
    ) -> str:
        """Append one `O(1)` `CATHDEL1` event delta frame with `flush` + `os.fsync`, then
        atomically advance the authenticated commit-tip HWM anchor (`recovered_tip_exact`)."""
        tx_i = self._validate_u64(tx_id, "tx_id")
        frame = self.encode_delta_frame(seq, tx_i, payload)
        frame_sha = sha256_bytes(frame)
        with self._exclusive_store_lock():
            # Clean any pre-decision unanchored genesis WAL/delta artifacts before reading HWM (`W5-02-S05-F03`)
            if (
                self.external_anchor is not None
                and not self.state_path.exists()
                and not self.hwm_path.exists()
                and (self.wal_path.exists() or self.delta_path.exists())
                and self.external_anchor.read_anchor(self._store_key) is None
            ):
                self._recover_locked()
            # Unconditionally enforce HWM monotonicity even on default-argument calls (`W1-11-S06-F08`)
            cur_anchor = self._read_hwm_anchor_locked(fail_on_corrupt=True)
            snap_ep: Optional[int] = None
            if snapshot_epoch is not None or tip_digest:
                snap_ep = (
                    _require_strict_int(snapshot_epoch, "snapshot_epoch", min_value=0)
                    if snapshot_epoch is not None
                    else (cur_anchor[0] if cur_anchor is not None else 0)
                )
                if tx_i < snap_ep:
                    raise ValueError(f"commit_epoch ({tx_i}) cannot be less than snapshot_epoch ({snap_ep}).")
            if self.external_anchor is not None and snap_ep is None:
                raise ValueError(
                    "EXTERNAL_ANCHOR_REQUIRED: append_delta_frame under external_anchor requires snapshot_epoch or tip_digest."
                )
            if cur_anchor is not None:
                if tx_i < cur_anchor[1]:
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: delta tx_id ({tx_i}) < committed HWM epoch ({cur_anchor[1]})."
                    )
                if snap_ep is not None and snap_ep < cur_anchor[0]:
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: HWM anchor ({snap_ep}, {tx_i}) < committed HWM ({cur_anchor[0]}, {cur_anchor[1]})."
                    )
                if tx_i == cur_anchor[1] and cur_anchor[2] and tip_digest:
                    if not _safe_compare_hex(cur_anchor[2], tip_digest, expected_len=len(cur_anchor[2])):
                        raise ValueError(
                            f"ANTI_ROLLBACK_VIOLATION: conflicting HWM tip digest for already-committed epoch {tx_i}."
                        )
            # Always lstat-check delta_path BEFORE checking .exists() to block dangling symlinks (`W1-11-S06-F08`)
            st_delta = self._verify_safe_local_file(self.delta_path, must_exist=False)
            is_genesis_delta = (
                cur_anchor is None
                and st_delta is None
                and not self.state_path.exists()
                and not self.hwm_path.exists()
            )
            # Steady-state O(1) verified tail-checkpoint path (`W1-10-S03-F07`, `W2-07-S04-F02`):
            # verifies mtime_ns, ctime_ns, head64 SHA, and cached last frame so in-place prefix
            # mutations trigger a full rescan immediately.
            fast_verified = False
            if st_delta is not None and self._delta_tail_cache is not None:
                (
                    c_dev,
                    c_ino,
                    c_size,
                    c_mtime_ns,
                    c_ctime_ns,
                    c_head64_sha,
                    c_off,
                    c_len,
                    c_seq,
                    c_tx,
                    c_sha,
                ) = self._delta_tail_cache
                if (
                    st_delta.st_dev == c_dev
                    and st_delta.st_ino == c_ino
                    and st_delta.st_size >= c_size
                    and int(st_delta.st_mtime_ns) == c_mtime_ns
                    and c_off + c_len == c_size
                ):
                    fst_chk, head_bytes, tail_bytes = self._read_head_tail_and_fstat_safe(self.delta_path, c_off)
                    if (
                        fst_chk.st_dev == c_dev
                        and fst_chk.st_ino == c_ino
                        and fst_chk.st_size >= c_size
                        and int(fst_chk.st_mtime_ns) == c_mtime_ns
                        and int(fst_chk.st_ctime_ns) == c_ctime_ns
                        and sha256_bytes(head_bytes) == c_head64_sha
                        and len(tail_bytes) >= c_len
                        and sha256_bytes(tail_bytes[:c_len]) == c_sha
                    ):
                        anchor_tx_cap = (
                            (cur_anchor[1] if cur_anchor is not None else 0)
                            if self.external_anchor is not None
                            else None
                        )
                        if len(tail_bytes) == c_len:
                            if (
                                seq > c_seq
                                and tx_i > c_tx
                                and (anchor_tx_cap is None or c_tx <= anchor_tx_cap)
                            ):
                                fast_verified = True
                        else:
                            extra = tail_bytes[c_len:]
                            try:
                                extra_frames, extra_end = self.iter_valid_delta_frames_with_end(extra)
                            except ValueError:
                                extra_frames, extra_end = [], -1
                            if extra_end == len(extra) and extra_frames:
                                prev_s, prev_t = c_seq, c_tx
                                mono_ok = anchor_tx_cap is None or c_tx <= anchor_tx_cap
                                for es, et, _ep in extra_frames:
                                    if es <= prev_s or et <= prev_t or (anchor_tx_cap is not None and et > anchor_tx_cap):
                                        mono_ok = False
                                        break
                                    prev_s, prev_t = es, et
                                if mono_ok and seq > prev_s and tx_i > prev_t:
                                    fast_verified = True
                if not fast_verified:
                    self._delta_tail_cache = None

            # Slow/fallback path: first open of an existing WAL, corruption, torn tail, or non-monotonic check
            existing_frames: List[Tuple[int, int, bytes]] = []
            if st_delta is not None and not fast_verified:
                existing_raw = self._read_bytes_safe(self.delta_path)
                existing_frames, valid_end = self.iter_valid_delta_frames_with_end(existing_raw)
                if self.external_anchor is not None:
                    # Wall-F3 (`W4-01-S04-F01`): cap and truncate any unanchored suffix frames above the
                    # external monotonic anchor commit epoch so a prior failed anchor publish never
                    # bricks retries or gets silently promoted into committed history.
                    anchor_tx_cap = cur_anchor[1] if cur_anchor is not None else 0
                    kept_frames: List[Tuple[int, int, bytes]] = []
                    kept_end = 0
                    hdr_len = len(DELTA_MAGIC) + 20
                    for f_seq, f_tx_id, f_payload in existing_frames:
                        if f_tx_id <= anchor_tx_cap:
                            kept_frames.append((f_seq, f_tx_id, f_payload))
                            kept_end += hdr_len + len(f_payload) + 32
                        else:
                            break
                    existing_frames = kept_frames
                    valid_end = kept_end
                if valid_end < len(existing_raw):
                    if cur_anchor is not None and cur_anchor[1] > cur_anchor[0]:
                        max_valid_tx = max((f_tx for _, f_tx, _ in existing_frames), default=cur_anchor[0])
                        if max_valid_tx < cur_anchor[1]:
                            raise ValueError(
                                f"WAL_DELTA_CORRUPTED: committed delta frame below HWM ({cur_anchor[1]}) "
                                f"failed integrity check (highest valid tx={max_valid_tx})."
                            )
                    if valid_end == 0:
                        self._unlink_safe(self.delta_path)
                    else:
                        self._atomic_write_replace(
                            self.delta_path,
                            self.work_dir / "events.wal.tmp",
                            existing_raw[:valid_end],
                        )
            # Check for exact-equal already-durable frame (idempotent return) or stale/conflicting writer (B01-02!)
            for f_seq, f_tx_id, f_payload in existing_frames:
                if f_seq == seq and f_tx_id == tx_i:
                    if f_payload == payload:
                        if snap_ep is not None:
                            self._advance_hwm_anchor_locked(snap_ep, tx_i, tip_digest)
                        return frame_sha
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: conflicting delta payload for already-committed (seq={seq}, tx_id={tx_i})."
                    )
                if f_seq >= seq or f_tx_id >= tx_i:
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: stale delta writer (seq={seq}, tx_id={tx_i}) behind committed WAL (seq={f_seq}, tx_id={f_tx_id})."
                    )
            if cur_anchor is not None and tx_i == cur_anchor[1]:
                # Already committed at tip (e.g. compacted into snapshot with matching tip_digest): idempotent success, NEVER duplicate-append!
                if cur_anchor[0] == tx_i and cur_anchor[2] and tip_digest and _safe_compare_hex(
                    cur_anchor[2], tip_digest, expected_len=len(cur_anchor[2])
                ):
                    return frame_sha
                raise ValueError(
                    f"ANTI_ROLLBACK_VIOLATION: stale delta writer for already-committed epoch {tx_i}."
                )
            open_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_APPEND
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_BINARY", 0)
            )
            fd = os.open(str(self.delta_path), open_flags, 0o600)
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                    raise ValueError(
                        f"UNSAFE_WAL_FILE: refusing hardlinked or non-regular delta file {self.delta_path.name!r}."
                    )
                with os.fdopen(fd, "ab", closefd=False) as f:
                    f.write(frame)
                    f.flush()
                    os.fsync(f.fileno())
                fst_after = os.fstat(fd)
            except BaseException:
                self._delta_tail_cache = None
                raise
            finally:
                os.close(fd)
            _fsync_dir_if_posix(self.work_dir)
            new_size = int(fst_after.st_size)
            frame_len = len(frame)
            if new_size >= frame_len:
                if new_size == frame_len:
                    head64_sha = sha256_bytes(frame[:64])
                elif fast_verified and self._delta_tail_cache is not None:
                    head64_sha = self._delta_tail_cache[5]
                else:
                    head64_sha = sha256_bytes(self._read_slice_safe(self.delta_path, 0, max_bytes=max(64, new_size))[:64])
                self._delta_tail_cache = (
                    int(fst_after.st_dev),
                    int(fst_after.st_ino),
                    new_size,
                    int(fst_after.st_mtime_ns),
                    int(fst_after.st_ctime_ns),
                    head64_sha,
                    new_size - frame_len,
                    frame_len,
                    int(seq),
                    int(tx_i),
                    frame_sha,
                )
            else:
                self._delta_tail_cache = None
            if snap_ep is not None:
                try:
                    self._advance_hwm_anchor_locked(
                        snap_ep,
                        tx_i,
                        tip_digest,
                        allow_missing_ext_on_genesis=is_genesis_delta,
                    )
                except BaseException:
                    self._delta_tail_cache = None
                    if is_genesis_delta:
                        # Mirror commit_image() genesis rollback (`W5-02-S05-F03`, `W5-04-S02-F05`):
                        # if neither external anchor nor local epoch.hwm committed, unlink unanchored genesis events.wal!
                        _unknown = object()
                        cur_after: Any = _unknown
                        try:
                            cur_after = self._read_hwm_anchor_locked(
                                fail_on_corrupt=False,
                                allow_missing_ext_on_genesis=True,
                            )
                        except Exception:
                            cur_after = _unknown
                        if cur_after is None:
                            self._unlink_safe(self.delta_path)
                            _fsync_dir_if_posix(self.work_dir)
                    raise
        return frame_sha

    def _retire_deltas_up_to_locked(self, cutoff_tx_id: int) -> None:
        """Retire ONLY delta frames covered by snapshot `cutoff_tx_id`, preserving any newer acknowledged deltas (B01-01!)."""
        self._delta_tail_cache = None
        if not self.delta_path.exists():
            return
        self._verify_safe_local_file(self.delta_path, must_exist=True)
        raw = self._read_bytes_safe(self.delta_path)
        frames, _ = self.iter_valid_delta_frames_with_end(raw)
        keep_chunks = [
            self.encode_delta_frame(f_seq, f_tx_id, f_payload)
            for (f_seq, f_tx_id, f_payload) in frames
            if int(f_tx_id) > int(cutoff_tx_id)
        ]
        if not keep_chunks:
            self._unlink_safe(self.delta_path)
            _fsync_dir_if_posix(self.work_dir)
        else:
            self._atomic_write_replace(
                self.delta_path,
                self.work_dir / "events.wal.tmp",
                b"".join(keep_chunks),
            )

    def truncate_deltas(self, *, up_to_tx_id: Optional[int] = None) -> None:
        """Retire compacted `events.wal` frames <= committed snapshot epoch under lock, retaining any newer deltas (B01-01)."""
        with self._exclusive_store_lock():
            if not self.delta_path.exists():
                return
            cutoff: Optional[int] = None
            if up_to_tx_id is not None:
                cutoff = self._validate_u64(up_to_tx_id, "up_to_tx_id")
            elif self.state_path.exists():
                cur_raw = self._read_bytes_safe(self.state_path)
                decoded_cur = self._decode_image_for_store(cur_raw)
                if decoded_cur is not None:
                    cutoff = int(decoded_cur[0])
            if cutoff is None:
                # No snapshot exists; only safe to unlink if no committed HWM exceeds 0
                hwm_a = self._read_hwm_anchor_locked(fail_on_corrupt=True)
                if hwm_a is not None and hwm_a[1] > 0:
                    return
                self._unlink_safe(self.delta_path)
                _fsync_dir_if_posix(self.work_dir)
                return
            self._retire_deltas_up_to_locked(cutoff)

    @staticmethod
    def encode_hwm(epoch: int) -> bytes:
        """Encode checksummed legacy monotonic high-water-mark epoch anchor (`CATHHWM1`)."""
        ep = AtomicWALStore._validate_u64(epoch, "epoch")
        body = HWM_MAGIC + struct.pack("<Q", ep)
        return body + hashlib.sha256(body).digest()

    @staticmethod
    def encode_hwm_v2(
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str = "",
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
    ) -> bytes:
        """Encode commit-tip HWM anchor (`CATHHWM2`) binding `(schema_domain, snapshot_epoch, commit_epoch, tip_digest)`."""
        snap_ep = AtomicWALStore._validate_u64(snapshot_epoch, "snapshot_epoch")
        comm_ep = AtomicWALStore._validate_u64(commit_epoch, "commit_epoch")
        if comm_ep < snap_ep:
            raise ValueError(f"commit_epoch ({comm_ep}) cannot be less than snapshot_epoch ({snap_ep}).")
        dom_s = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        tip_s = _guards_require_utf8_str(tip_digest, "tip_digest")
        if not tip_s.isascii():
            raise ValueError("tip_digest must be ASCII.")
        dom_b = dom_s.encode("utf-8")
        tip_b = tip_s.encode("ascii")
        if len(dom_b) > 65535:
            raise ValueError("schema_domain UTF-8 byte length exceeds uint16 header limit (65535).")
        if len(tip_b) > 65535:
            raise ValueError("tip_digest byte length exceeds uint16 header limit (65535).")
        auth_mode = 1 if root_credential is not None else 0
        body = HWM_V2_MAGIC + struct.pack("<BQQHH", auth_mode, snap_ep, comm_ep, len(dom_b), len(tip_b)) + dom_b + tip_b
        if root_credential is not None:
            tag = root_credential.sign_hwm_anchor(dom_s, snap_ep, comm_ep, tip_s)
        else:
            tag = hashlib.sha256(body).digest()
        return body + tag

    @staticmethod
    def decode_hwm_anchor(
        raw_bytes: bytes,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
    ) -> Optional[Tuple[int, int, str]]:
        """Validate `epoch.hwm` integrity, `schema_domain` (in BOTH auth and unauth modes), and RootCredential HMAC."""
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            return None
        raw = bytes(raw_bytes)
        if raw.startswith(HWM_V2_MAGIC):
            hdr_len = len(HWM_V2_MAGIC) + 21  # B + Q + Q + H + H
            if len(raw) < hdr_len + 32:
                return None
            auth_mode, snap_ep, comm_ep, dom_len, tip_len = struct.unpack(
                "<BQQHH", raw[len(HWM_V2_MAGIC) : hdr_len]
            )
            if len(raw) != hdr_len + dom_len + tip_len + 32 or comm_ep < snap_ep:
                return None
            dom_start = hdr_len
            tip_start = dom_start + dom_len
            try:
                dom_s = raw[dom_start:tip_start].decode("utf-8")
                tip_s = raw[tip_start : tip_start + tip_len].decode("ascii")
            except UnicodeDecodeError:
                return None
            if dom_s != str(schema_domain):
                return None
            body = raw[:-32]
            tag = raw[-32:]
            if root_credential is not None:
                if auth_mode != 1:
                    return None
                if not root_credential.verify_hwm_anchor(dom_s, int(snap_ep), int(comm_ep), tip_s, tag):
                    return None
                return int(snap_ep), int(comm_ep), tip_s
            if auth_mode == 0:
                if not hmac.compare_digest(hashlib.sha256(body).digest(), tag):
                    return None
                return int(snap_ep), int(comm_ep), tip_s
            return None

        if root_credential is not None:
            return None
        if len(raw) != len(HWM_MAGIC) + 8 + 32 or not raw.startswith(HWM_MAGIC):
            return None
        body = raw[:-32]
        if not hmac.compare_digest(hashlib.sha256(body).digest(), raw[-32:]):
            return None
        ep = int(struct.unpack("<Q", raw[len(HWM_MAGIC) : len(HWM_MAGIC) + 8])[0])
        return ep, ep, ""

    @staticmethod
    def decode_hwm(raw_bytes: bytes) -> Optional[int]:
        """Inspect unauthenticated `epoch.hwm` and return committed epoch int or `None`.

        Fails closed (`None`) on `CATHHWM2` `auth_mode == 1` (use `decode_hwm_anchor` with
        `root_credential` for HMAC-authenticated frames; `W1-11-S06-F09`).
        """
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            return None
        raw = bytes(raw_bytes)
        if raw.startswith(HWM_V2_MAGIC):
            hdr_len = len(HWM_V2_MAGIC) + 21
            if len(raw) < hdr_len + 32:
                return None
            auth_mode, snap_ep, comm_ep, dom_len, tip_len = struct.unpack(
                "<BQQHH", raw[len(HWM_V2_MAGIC) : hdr_len]
            )
            if len(raw) != hdr_len + dom_len + tip_len + 32 or comm_ep < snap_ep:
                return None
            if auth_mode != 0:
                return None
            dom_start = hdr_len
            tip_start = dom_start + dom_len
            try:
                raw[dom_start:tip_start].decode("utf-8")
                raw[tip_start : tip_start + tip_len].decode("ascii")
            except UnicodeDecodeError:
                return None
            if not hmac.compare_digest(hashlib.sha256(raw[:-32]).digest(), raw[-32:]):
                return None
            return int(comm_ep)
        if len(raw) != len(HWM_MAGIC) + 8 + 32 or not raw.startswith(HWM_MAGIC):
            return None
        body = raw[:-32]
        if not hmac.compare_digest(hashlib.sha256(body).digest(), raw[-32:]):
            return None
        return int(struct.unpack("<Q", raw[len(HWM_MAGIC) : len(HWM_MAGIC) + 8])[0])

    _EMPTY_TIP_PLACEHOLDER_SHA: str = sha256_bytes(b"EMPTY_TIP_PLACEHOLDER")

    @classmethod
    def _tips_compatible(cls, local_tip: str, ext_tip: str) -> bool:
        if local_tip == ext_tip:
            return True
        if not local_tip and ext_tip == cls._EMPTY_TIP_PLACEHOLDER_SHA:
            return True
        if not ext_tip and local_tip == cls._EMPTY_TIP_PLACEHOLDER_SHA:
            return True
        if local_tip and ext_tip and len(local_tip) == len(ext_tip):
            return _safe_compare_hex(local_tip, ext_tip, expected_len=len(ext_tip))
        return False

    def _read_hwm_anchor_locked(
        self,
        *,
        fail_on_corrupt: bool = True,
        allow_missing_ext_on_genesis: bool = False,
    ) -> Optional[Tuple[int, int, str]]:
        local_anchor: Optional[Tuple[int, int, str]] = None
        if self.hwm_path.exists():
            raw = self._read_bytes_safe(self.hwm_path)
            local_anchor = self.decode_hwm_anchor(
                raw,
                root_credential=self.root_credential,
                schema_domain=self.schema_domain,
            )
            if local_anchor is None:
                if fail_on_corrupt:
                    raise ValueError(
                        f"HWM_AUTH_FAILED: epoch.hwm failed integrity/HMAC or schema_domain ({self.schema_domain!r}) check."
                    )
                return None
        ext_anchor: Optional[Tuple[int, int, str]] = None
        if self.external_anchor is not None:
            ext_anchor = self.external_anchor.read_anchor(self._store_key)
            if (
                ext_anchor is None
                and self.fail_closed_on_missing_anchor
                and not allow_missing_ext_on_genesis
                and (self.state_path.exists() or self.wal_path.exists() or self.hwm_path.exists() or self.delta_path.exists())
            ):
                raise ValueError("EXTERNAL_ANCHOR_MISSING: configured external monotonic anchor is absent.")
        if ext_anchor is not None:
            if local_anchor is not None:
                if local_anchor[1] > ext_anchor[1] or local_anchor[0] > ext_anchor[0]:
                    if fail_on_corrupt:
                        raise ValueError(
                            "EXTERNAL_ANCHOR_MISMATCH: local epoch.hwm exceeds external monotonic anchor."
                        )
                    return None
                if ext_anchor[1] == local_anchor[1] and ext_anchor[2] and not self._tips_compatible(local_anchor[2], ext_anchor[2]):
                    if fail_on_corrupt:
                        raise ValueError("EXTERNAL_ANCHOR_MISMATCH: local epoch.hwm tip diverges from external anchor.")
                    return None
            return ext_anchor
        return local_anchor

    def _read_valid_hwm_locked(self) -> Optional[int]:
        anchor = self._read_hwm_anchor_locked(fail_on_corrupt=True)
        return None if anchor is None else anchor[1]

    def _advance_hwm_anchor_locked(
        self,
        snapshot_epoch: int,
        commit_epoch: int,
        tip_digest: str = "",
        *,
        allow_missing_ext_on_genesis: bool = False,
        write_external_anchor: bool = True,
    ) -> None:
        cur = self._read_hwm_anchor_locked(
            fail_on_corrupt=True,
            allow_missing_ext_on_genesis=allow_missing_ext_on_genesis,
        )
        local_anchor: Optional[Tuple[int, int, str]] = None
        existing_is_v2 = False
        if self.hwm_path.exists():
            raw_hwm = self._read_bytes_safe(self.hwm_path)
            existing_is_v2 = raw_hwm.startswith(HWM_V2_MAGIC)
            local_anchor = self.decode_hwm_anchor(
                raw_hwm,
                root_credential=self.root_credential,
                schema_domain=self.schema_domain,
            )
        ext_anchor: Optional[Tuple[int, int, str]] = (
            self.external_anchor.read_anchor(self._store_key) if self.external_anchor is not None else None
        )
        snap_ep = self._validate_u64(snapshot_epoch, "snapshot_epoch")
        comm_ep = self._validate_u64(commit_epoch, "commit_epoch")
        if comm_ep < snap_ep:
            raise ValueError(f"commit_epoch ({comm_ep}) cannot be less than snapshot_epoch ({snap_ep}).")
        tip_s = _guards_require_utf8_str(tip_digest, "tip_digest")
        if tip_s and not tip_s.isascii():
            raise ValueError("tip_digest must be ASCII.")
        if len(tip_s.encode("ascii")) > 65535:
            raise ValueError("tip_digest byte length exceeds uint16 header limit (65535).")
        if cur is not None:
            if comm_ep < cur[1] or snap_ep < cur[0]:
                raise ValueError(
                    f"ANTI_ROLLBACK_VIOLATION: HWM anchor ({snap_ep}, {comm_ep}) < committed HWM ({cur[0]}, {cur[1]})."
                )
            if comm_ep == cur[1]:
                # Check tip conflict whenever commit_epoch matches cur[1], REGARDLESS of snap_ep!
                if cur[2] and not tip_s:
                    # Never allow empty tip to erase a committed non-empty tip!
                    tip_s = cur[2]
                elif cur[2] and tip_s and not self._tips_compatible(tip_s, cur[2]):
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: conflicting HWM tip digest for already-committed epoch {comm_ep}."
                    )
        # When backed by an ExternalAnchorBackend, normalize empty tip identically for BOTH
        # external witness and local epoch.hwm so they never desync (`W01-A05-F04`)!
        if self.external_anchor is not None and not tip_s:
            tip_s = self._EMPTY_TIP_PLACEHOLDER_SHA
        local_matches = (
            local_anchor is not None
            and local_anchor[0] == snap_ep
            and local_anchor[1] == comm_ep
            and self._tips_compatible(local_anchor[2], tip_s)
        )
        ext_matches = (
            ext_anchor is not None
            and ext_anchor[0] == snap_ep
            and ext_anchor[1] == comm_ep
            and self._tips_compatible(ext_anchor[2], tip_s)
        )
        # Only early-return when local epoch.hwm ITSELF already matches (fixes crash-desync W1-11-S06-F01!)
        if local_matches and (self.external_anchor is None or not write_external_anchor or ext_matches):
            self._last_hwm_anchor = (snap_ep, comm_ep, tip_s)
            return
        if (
            self.root_credential is not None
            or tip_s
            or snap_ep != comm_ep
            or self.schema_domain != "raw_wal"
            or existing_is_v2
        ):
            enc = self.encode_hwm_v2(
                snap_ep,
                comm_ep,
                tip_s,
                root_credential=self.root_credential,
                schema_domain=self.schema_domain,
            )
        else:
            enc = self.encode_hwm(comm_ep)
        # Wall-F3 strict ordering: advance external monotonic anchor BEFORE local epoch.hwm (`W01-A02-F03`)!
        if write_external_anchor and self.external_anchor is not None and not ext_matches:
            self.external_anchor.write_anchor(self._store_key, snap_ep, comm_ep, tip_s)
        if not local_matches:
            self._atomic_write_replace(self.hwm_path, self.hwm_tmp, enc)
        self._last_hwm_anchor = (snap_ep, comm_ep, tip_s)

    def _advance_hwm_locked(self, epoch: int, tip_digest: str = "") -> None:
        self._advance_hwm_anchor_locked(int(epoch), int(epoch), tip_digest)

    @staticmethod
    def _validate_u64(value: Any, name: str) -> int:
        return _require_strict_int(value, name, min_value=0, max_value=_U64_MAX)

    @staticmethod
    def _validate_bytes_payload(payload: Any, name: str) -> bytes:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ValueError(f"{name} must be bytes-like (got {type(payload).__name__}).")
        raw = bytes(payload)
        if len(raw) > _U32_MAX:
            raise ValueError(f"{name} exceeds uint32 length cap ({len(raw)} > {_U32_MAX}).")
        return raw

    @staticmethod
    def encode_image(
        epoch: int,
        payload: bytes,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
    ) -> bytes:
        ep = AtomicWALStore._validate_u64(epoch, "epoch")
        raw_payload = AtomicWALStore._validate_bytes_payload(payload, "payload")
        if root_credential is None:
            header = IMG_MAGIC + struct.pack("<QI", ep, len(raw_payload))
            digest = hashlib.sha256(header + raw_payload).digest()
            return header + raw_payload + digest
        dom_s = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        dom_b = dom_s.encode("utf-8")
        if len(dom_b) > 65535:
            raise ValueError("schema_domain UTF-8 byte length exceeds uint16 header limit (65535).")
        header = IMG_V2_MAGIC + struct.pack("<BQHI", 1, ep, len(dom_b), len(raw_payload))
        body = header + dom_b + raw_payload
        sha_tag = hashlib.sha256(body).digest()
        mac_tag = root_credential.sign_wal_frame("wal_img", dom_s, ep, raw_payload)
        return body + sha_tag + mac_tag

    @staticmethod
    def decode_image(
        image_bytes: bytes,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
        reject_authenticated_without_cred: bool = False,
    ) -> Optional[Tuple[int, bytes]]:
        if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
            return None
        raw = bytes(image_bytes)
        if raw.startswith(IMG_V2_MAGIC):
            hdr_len = len(IMG_V2_MAGIC) + 15  # B + Q + H + I
            if len(raw) < hdr_len + 64:
                return None
            auth_mode, epoch, dom_len, payload_len = struct.unpack("<BQHI", raw[len(IMG_V2_MAGIC) : hdr_len])
            if len(raw) != hdr_len + dom_len + payload_len + 64 or auth_mode != 1:
                return None
            dom_start = hdr_len
            pay_start = dom_start + dom_len
            pay_end = pay_start + payload_len
            try:
                dom_s = raw[dom_start:pay_start].decode("utf-8")
            except UnicodeDecodeError:
                return None
            body = raw[:pay_end]
            sha_tag = raw[pay_end : pay_end + 32]
            mac_tag = raw[pay_end + 32 : pay_end + 64]
            if not hmac.compare_digest(hashlib.sha256(body).digest(), sha_tag):
                return None
            payload = raw[pay_start:pay_end]
            if root_credential is not None:
                if dom_s != str(schema_domain):
                    return None
                if not root_credential.verify_wal_frame("wal_img", dom_s, int(epoch), payload, mac_tag):
                    return None
                return int(epoch), payload
            if reject_authenticated_without_cred:
                return None
            return int(epoch), payload

        if root_credential is not None:
            return None
        min_len = len(IMG_MAGIC) + 12 + 32
        if len(raw) < min_len or not raw.startswith(IMG_MAGIC):
            return None
        epoch, payload_len = struct.unpack("<QI", raw[len(IMG_MAGIC) : len(IMG_MAGIC) + 12])
        if len(raw) != len(IMG_MAGIC) + 12 + payload_len + 32:
            return None
        body = raw[:-32]
        if not hmac.compare_digest(hashlib.sha256(body).digest(), raw[-32:]):
            return None
        payload = raw[len(IMG_MAGIC) + 12 : len(IMG_MAGIC) + 12 + payload_len]
        return int(epoch), payload

    @staticmethod
    def encode_wal_record(
        tx_id: int,
        image_bytes: bytes,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
    ) -> bytes:
        tx = AtomicWALStore._validate_u64(tx_id, "tx_id")
        raw_img = AtomicWALStore._validate_bytes_payload(image_bytes, "image_bytes")
        if root_credential is None:
            header = WAL_MAGIC + struct.pack("<QI", tx, len(raw_img))
            digest = hashlib.sha256(header + raw_img).digest()
            return header + raw_img + digest
        dom_s = _guards_require_utf8_str(schema_domain, "schema_domain", allow_empty=False)
        dom_b = dom_s.encode("utf-8")
        if len(dom_b) > 65535:
            raise ValueError("schema_domain UTF-8 byte length exceeds uint16 header limit (65535).")
        header = WAL_V2_MAGIC + struct.pack("<BQHI", 1, tx, len(dom_b), len(raw_img))
        body = header + dom_b + raw_img
        sha_tag = hashlib.sha256(body).digest()
        mac_tag = root_credential.sign_wal_frame("wal_rec", dom_s, tx, raw_img)
        return body + sha_tag + mac_tag

    @staticmethod
    def parse_valid_wal_with_tx(
        wal_bytes: bytes,
        *,
        root_credential: Optional[RootCredential] = None,
        schema_domain: str = "raw_wal",
        reject_authenticated_without_cred: bool = False,
    ) -> Optional[Tuple[int, bytes]]:
        """Validate WAL frame integrity (and RootCredential HMAC when configured) -> `(tx_id, img_bytes)`."""
        if not isinstance(wal_bytes, (bytes, bytearray, memoryview)):
            return None
        raw = bytes(wal_bytes)
        if raw.startswith(WAL_V2_MAGIC):
            hdr_len = len(WAL_V2_MAGIC) + 15
            if len(raw) < hdr_len + 64:
                return None
            auth_mode, tx_id, dom_len, img_len = struct.unpack("<BQHI", raw[len(WAL_V2_MAGIC) : hdr_len])
            if len(raw) != hdr_len + dom_len + img_len + 64 or auth_mode != 1:
                return None
            dom_start = hdr_len
            img_start = dom_start + dom_len
            img_end = img_start + img_len
            try:
                dom_s = raw[dom_start:img_start].decode("utf-8")
            except UnicodeDecodeError:
                return None
            body = raw[:img_end]
            sha_tag = raw[img_end : img_end + 32]
            mac_tag = raw[img_end + 32 : img_end + 64]
            if not hmac.compare_digest(hashlib.sha256(body).digest(), sha_tag):
                return None
            img_bytes = raw[img_start:img_end]
            if root_credential is not None:
                if dom_s != str(schema_domain):
                    return None
                if not root_credential.verify_wal_frame("wal_rec", dom_s, int(tx_id), img_bytes, mac_tag):
                    return None
                return int(tx_id), img_bytes
            if reject_authenticated_without_cred:
                return None
            return int(tx_id), img_bytes

        if root_credential is not None:
            return None
        min_len = len(WAL_MAGIC) + 12 + 32
        if len(raw) < min_len or not raw.startswith(WAL_MAGIC):
            return None
        tx_id, img_len = struct.unpack("<QI", raw[len(WAL_MAGIC) : len(WAL_MAGIC) + 12])
        if len(raw) != len(WAL_MAGIC) + 12 + img_len + 32:
            return None
        body = raw[:-32]
        if not hmac.compare_digest(hashlib.sha256(body).digest(), raw[-32:]):
            return None
        return int(tx_id), raw[len(WAL_MAGIC) + 12 : len(WAL_MAGIC) + 12 + img_len]

    @staticmethod
    def parse_valid_wal(wal_bytes: bytes) -> Optional[bytes]:
        parsed = AtomicWALStore.parse_valid_wal_with_tx(wal_bytes)
        if parsed is None:
            return None
        return parsed[1]

    def _decode_image_for_store(self, raw: bytes) -> Optional[Tuple[int, bytes]]:
        return self.decode_image(
            raw,
            root_credential=self.root_credential,
            schema_domain=self.schema_domain,
            reject_authenticated_without_cred=(self.root_credential is None),
        )

    def _parse_wal_for_store(self, raw: bytes) -> Optional[Tuple[int, bytes]]:
        return self.parse_valid_wal_with_tx(
            raw,
            root_credential=self.root_credential,
            schema_domain=self.schema_domain,
            reject_authenticated_without_cred=(self.root_credential is None),
        )

    _MAX_WAL_READ_BYTES: int = 256 * 1024 * 1024

    @staticmethod
    def _verify_safe_local_file(path: Path, *, must_exist: bool = False) -> Optional[os.stat_result]:
        """Reject symlinks, NTFS reparse points, non-regular files, and multi-hardlink aliases (`W01-A02-F07`)."""
        return _verify_safe_local_file_path(path, must_exist=must_exist)

    @classmethod
    def _read_head_tail_and_fstat_safe(
        cls,
        path: Path,
        tail_offset: int,
        *,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> Tuple[os.stat_result, bytes, bytes]:
        """Read `os.fstat(fd)`, first 64 head bytes, and tail slice starting at `tail_offset` in one descriptor.

        Comparing `os.fstat().st_ctime_ns` consistently against the `os.fstat(fd).st_ctime_ns` captured
        on write preserves Windows NTFS ChangeTime detection (under in-place write + `os.utime`) without
        suffering permanent CreationTime-vs-ChangeTime cache misses (`W3-04-S03-F04`).
        """
        off = _require_strict_int(tail_offset, "tail_offset", min_value=0)
        delay = 0.0005
        for attempt in range(25):
            try:
                st = cls._verify_safe_local_file(path, must_exist=True)
                if st is not None and st.st_size > max_bytes:
                    raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({st.st_size} > {max_bytes}).")
                with open(path, "rb") as f:
                    fst = os.fstat(f.fileno())
                    if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                        raise ValueError(
                            f"UNSAFE_WAL_FILE: {path.name!r} is non-regular or hardlinked (nlink={fst.st_nlink})."
                        )
                    if fst.st_size > max_bytes:
                        raise ValueError(
                            f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({fst.st_size} > {max_bytes})."
                        )
                    head_bytes = f.read(64)
                    if off >= fst.st_size:
                        tail_bytes = b""
                    else:
                        f.seek(off)
                        rem_cap = max_bytes - off + 1
                        chunks: List[bytes] = []
                        total_read = 0
                        read_step = min(max(int(fst.st_size - off) + 1, 4096), 1024 * 1024)
                        while True:
                            rem = rem_cap - total_read
                            chunk = f.read(min(read_step, rem))
                            if not chunk:
                                break
                            total_read += len(chunk)
                            if off + total_read > max_bytes:
                                raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeded max_bytes during read.")
                            chunks.append(chunk)
                            read_step = 1024 * 1024
                        tail_bytes = chunks[0] if len(chunks) == 1 else (b"".join(chunks) if chunks else b"")
                return fst, head_bytes, tail_bytes
            except PermissionError:
                if os.name != "nt" or attempt == 24:
                    raise
                time.sleep(delay)
        raise RuntimeError(f"Failed to read WAL head/tail from {path.name!r}.")

    @classmethod
    def _read_slice_safe(cls, path: Path, offset: int, *, max_bytes: int = 256 * 1024 * 1024) -> bytes:
        """Read bytes starting at `offset` with symlink/hardlink & size guards (`O(1)` tail verify)."""
        off = _require_strict_int(offset, "offset", min_value=0)
        delay = 0.0005
        for attempt in range(25):
            try:
                st = cls._verify_safe_local_file(path, must_exist=True)
                if st is not None and st.st_size > max_bytes:
                    raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({st.st_size} > {max_bytes}).")
                with open(path, "rb") as f:
                    fst = os.fstat(f.fileno())
                    if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                        raise ValueError(
                            f"UNSAFE_WAL_FILE: {path.name!r} is non-regular or hardlinked (nlink={fst.st_nlink})."
                        )
                    if fst.st_size > max_bytes:
                        raise ValueError(
                            f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({fst.st_size} > {max_bytes})."
                        )
                    if off >= fst.st_size:
                        return b""
                    f.seek(off)
                    rem_cap = max_bytes - off + 1
                    chunks: List[bytes] = []
                    total_read = 0
                    read_step = min(max(int(fst.st_size - off) + 1, 4096), 1024 * 1024)
                    while True:
                        rem = rem_cap - total_read
                        chunk = f.read(min(read_step, rem))
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if off + total_read > max_bytes:
                            raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeded max_bytes during read.")
                        chunks.append(chunk)
                        read_step = 1024 * 1024
                return chunks[0] if len(chunks) == 1 else (b"".join(chunks) if chunks else b"")
            except PermissionError:
                if os.name != "nt" or attempt == 24:
                    raise
                time.sleep(delay)
        raise RuntimeError(f"Failed to read WAL slice from {path.name!r}.")

    @classmethod
    def _read_bytes_safe(cls, path: Path, *, max_bytes: int = 256 * 1024 * 1024) -> bytes:
        """Read bytes with bounded retry for transient Windows sharing violations, symlink/hardlink & size guards."""
        delay = 0.0005
        for attempt in range(25):
            try:
                st = cls._verify_safe_local_file(path, must_exist=True)
                if st is not None and st.st_size > max_bytes:
                    raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({st.st_size} > {max_bytes}).")
                with open(path, "rb") as f:
                    fst = os.fstat(f.fileno())
                    if not stat.S_ISREG(fst.st_mode) or fst.st_nlink > 1:
                        raise ValueError(
                            f"UNSAFE_WAL_FILE: {path.name!r} is non-regular or hardlinked (nlink={fst.st_nlink})."
                        )
                    if fst.st_size > max_bytes:
                        raise ValueError(
                            f"WAL_FILE_TOO_LARGE: {path.name!r} exceeds max_bytes ({fst.st_size} > {max_bytes})."
                        )
                    chunks: List[bytes] = []
                    total_read = 0
                    read_step = min(max(int(fst.st_size) + 1, 4096), 1024 * 1024)
                    while True:
                        rem = max_bytes - total_read + 1
                        chunk = f.read(min(read_step, rem))
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if total_read > max_bytes:
                            raise ValueError(f"WAL_FILE_TOO_LARGE: {path.name!r} exceeded max_bytes during read.")
                        chunks.append(chunk)
                        read_step = 1024 * 1024
                return chunks[0] if len(chunks) == 1 else (b"".join(chunks) if chunks else b"")
            except PermissionError:
                if os.name != "nt" or attempt == 24:
                    raise
                time.sleep(delay)
                delay = min(delay * 1.5, 0.01)
        raise PermissionError(f"Unable to read {path.name!r} after retries.")

    @staticmethod
    def _unlink_safe(path: Path) -> None:
        delay = 0.0005
        for attempt in range(25):
            try:
                path.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                if os.name != "nt" or attempt == 24:
                    raise
                time.sleep(delay)
                delay = min(delay * 1.5, 0.01)

    @classmethod
    def _atomic_write_replace(cls, target: Path, tmp: Path, data: bytes) -> None:
        cls._verify_safe_local_file(target, must_exist=False)
        stage_tmp = target.parent / f"{tmp.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
        try:
            with open(stage_tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            delay = 0.0005
            for attempt in range(25):
                try:
                    os.replace(stage_tmp, target)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 24:
                        raise
                    time.sleep(delay)
                    delay = min(delay * 1.5, 0.01)
            _fsync_dir_if_posix(target.parent)
        except Exception:
            AtomicWALStore._unlink_safe(stage_tmp)
            raise

    def has_corrupt_state(self) -> bool:
        """Return True iff `epoch.hwm`, `external_anchor`, or `state.bin` is corrupt, stale below HWM, or tip-mismatched."""
        with self._exclusive_store_lock():
            if self._last_recovery_corrupt:
                return True
            hwm_anchor: Optional[Tuple[int, int, str]] = None
            if self.hwm_path.exists() or self.external_anchor is not None:
                try:
                    hwm_anchor = self._read_hwm_anchor_locked(fail_on_corrupt=True)
                except ValueError:
                    return True
                if hwm_anchor is None and self.hwm_path.exists():
                    return True
            if hwm_anchor is not None and not self.state_path.exists():
                return True
            if not self.state_path.exists():
                return False
            if self.root_credential is not None and hwm_anchor is None:
                # Authenticated commit always writes epoch.hwm strictly BEFORE state.bin (`W01-A02-F01`).
                return True
            try:
                raw = self._read_bytes_safe(self.state_path)
            except ValueError:
                return True
            dec = self._decode_image_for_store(raw)
            if dec is None:
                return True
            if hwm_anchor is not None:
                hwm_snap_ep, hwm_commit_ep, hwm_tip = hwm_anchor
                if dec[0] < hwm_snap_ep:
                    return True
                if (self.root_credential is not None or self.external_anchor is not None) and dec[0] > hwm_commit_ep:
                    return True
                if (
                    hwm_commit_ep == hwm_snap_ep
                    and dec[0] == hwm_snap_ep
                    and hwm_tip
                    and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
                    and self.schema_domain != "ledger"
                    and not _safe_compare_hex(sha256_bytes(raw), hwm_tip)
                ):
                    return True
            return False

    def read_committed(self) -> Optional[bytes]:
        """Thread-safe, HWM- and external-anchor-verified read of `state.bin` image bytes (or `None` if invalid/stale)."""
        with self._exclusive_store_lock():
            hwm_anchor: Optional[Tuple[int, int, str]] = None
            if self.hwm_path.exists() or self.external_anchor is not None:
                try:
                    hwm_anchor = self._read_hwm_anchor_locked(fail_on_corrupt=True)
                except ValueError:
                    return None
                if hwm_anchor is None and self.hwm_path.exists():
                    return None
            if not self.state_path.exists():
                return None
            if self.root_credential is not None and hwm_anchor is None:
                return None
            try:
                raw = self._read_bytes_safe(self.state_path)
            except ValueError:
                return None
            dec = self._decode_image_for_store(raw)
            if dec is None:
                return None
            if hwm_anchor is not None:
                hwm_snap_ep, hwm_commit_ep, hwm_tip = hwm_anchor
                if dec[0] < hwm_snap_ep:
                    return None
                if (self.root_credential is not None or self.external_anchor is not None) and dec[0] > hwm_commit_ep:
                    return None
                if (
                    hwm_commit_ep == hwm_snap_ep
                    and dec[0] == hwm_snap_ep
                    and hwm_tip
                    and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
                    and self.schema_domain != "ledger"
                    and not _safe_compare_hex(sha256_bytes(raw), hwm_tip)
                ):
                    return None
            return raw

    def commit_image(self, tx_id: int, image_bytes: bytes, *, tip_digest: Optional[str] = None) -> str:
        """Atomically commit `image_bytes` via authenticated WAL -> HWM -> apply -> GC."""
        tx_id_int = self._validate_u64(tx_id, "tx_id")
        # Accept either pre-authenticated CATHIMG2 (matching store) or unauthenticated CATHIMG1
        # (auto-upgraded to authenticated CATHIMG2 when self.root_credential is set).
        if self.root_credential is not None:
            decoded_auth = self._decode_image_for_store(image_bytes)
            if decoded_auth is not None:
                new_epoch, raw_payload = decoded_auth
                img_bytes = bytes(image_bytes)
            else:
                decoded_plain = self.decode_image(image_bytes, reject_authenticated_without_cred=True)
                if decoded_plain is None:
                    raise ValueError(
                        "AtomicWALStore.commit_image requires validly framed AtomicWALStore.encode_image() bytes."
                    )
                new_epoch, raw_payload = decoded_plain
                img_bytes = self.encode_image(
                    new_epoch,
                    raw_payload,
                    root_credential=self.root_credential,
                    schema_domain=self.schema_domain,
                )
        else:
            decoded_new = self._decode_image_for_store(image_bytes)
            if decoded_new is None:
                raise ValueError(
                    "AtomicWALStore.commit_image requires validly framed AtomicWALStore.encode_image() bytes."
                )
            new_epoch, _raw_payload = decoded_new
            img_bytes = bytes(image_bytes)

        if tx_id_int != new_epoch:
            raise ValueError(
                f"TX_EPOCH_DESYNC: WAL tx_id {tx_id_int} != wrapped image epoch {new_epoch}."
            )
        img_sha = sha256_bytes(img_bytes)
        resolved_tip = img_sha if tip_digest is None else _guards_require_utf8_str(tip_digest, "tip_digest")
        if resolved_tip and not resolved_tip.isascii():
            raise ValueError("tip_digest must be ASCII.")
        if self.schema_domain != "ledger" and resolved_tip not in ("", img_sha):
            raise ValueError(
                "INVALID_TIP_DIGEST: non-ledger AtomicWALStore requires tip_digest to be None, '', or sha256(image_bytes)."
            )
        wal_rec = self.encode_wal_record(
            tx_id_int,
            img_bytes,
            root_credential=self.root_credential,
            schema_domain=self.schema_domain,
        )

        with self._exclusive_store_lock():
            if (
                self.wal_path.exists()
                or (
                    self.external_anchor is not None
                    and self.delta_path.exists()
                    and not self.state_path.exists()
                    and not self.hwm_path.exists()
                )
                or any(self.work_dir.glob("wal.tmp*"))
                or any(self.work_dir.glob("state.tmp*"))
                or any(self.work_dir.glob("epoch.hwm.tmp*"))
            ):
                self._recover_locked()

            hwm_anchor = self._read_hwm_anchor_locked(fail_on_corrupt=True)
            if self.root_credential is not None and self.state_path.exists() and hwm_anchor is None:
                raise ValueError(
                    "CORRUPTED_STATE_ON_DISK: authenticated state.bin exists without epoch.hwm; "
                    "refusing to overwrite corrupted state."
                )
            if hwm_anchor is not None and not self.state_path.exists():
                if hwm_anchor[0] > 0 or not self.delta_path.exists():
                    raise ValueError(
                        "CORRUPTED_STATE_ON_DISK: state.bin is missing while monotonic HWM anchor exists."
                    )
            if hwm_anchor is not None and new_epoch < hwm_anchor[1]:
                raise ValueError(
                    f"ANTI_ROLLBACK_VIOLATION: commit epoch {new_epoch} < monotonic HWM epoch {hwm_anchor[1]}."
                )
            if (
                hwm_anchor is not None
                and new_epoch == hwm_anchor[1]
                and hwm_anchor[2]
                and resolved_tip
                and not self._tips_compatible(resolved_tip, hwm_anchor[2])
            ):
                raise ValueError(
                    f"ANTI_ROLLBACK_VIOLATION: conflicting HWM tip digest for already-committed epoch {new_epoch}."
                )

            # Validate events.wal BEFORE writing wal.log or advancing HWM/external anchor (`W2-07-S04-F02`)
            if self.delta_path.exists():
                self._verify_safe_local_file(self.delta_path, must_exist=True)
                raw_deltas_pre = self._read_bytes_safe(self.delta_path)
                pre_frames, pre_valid_end = self.iter_valid_delta_frames_with_end(raw_deltas_pre)
                if pre_valid_end < len(raw_deltas_pre) and hwm_anchor is not None and hwm_anchor[1] > hwm_anchor[0]:
                    max_pre_tx = max((f_tx for _, f_tx, _ in pre_frames), default=hwm_anchor[0])
                    if max_pre_tx < hwm_anchor[1]:
                        raise ValueError(
                            f"WAL_DELTA_CORRUPTED: committed delta frame below HWM ({hwm_anchor[1]}) "
                            f"failed integrity check before snapshot commit (highest valid tx={max_pre_tx})."
                        )

            if self.state_path.exists():
                cur_raw = self._read_bytes_safe(self.state_path)
                decoded_cur = self._decode_image_for_store(cur_raw)
                if decoded_cur is None:
                    raise ValueError(
                        "CORRUPTED_STATE_ON_DISK: state.bin failed integrity check with no valid WAL; "
                        "refusing to overwrite corrupted state."
                    )
                cur_epoch = decoded_cur[0]
                if hwm_anchor is not None and cur_epoch < hwm_anchor[0]:
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: on-disk state.bin epoch {cur_epoch} < HWM snapshot epoch {hwm_anchor[0]}."
                    )
                if (
                    (self.root_credential is not None or self.external_anchor is not None)
                    and hwm_anchor is not None
                    and cur_epoch > hwm_anchor[1]
                ):
                    raise ValueError(
                        f"CORRUPTED_STATE_ON_DISK: on-disk state.bin epoch {cur_epoch} > HWM commit epoch {hwm_anchor[1]}."
                    )
                if (
                    hwm_anchor is not None
                    and hwm_anchor[0] == hwm_anchor[1] == cur_epoch
                    and hwm_anchor[2]
                    and hwm_anchor[2] != self._EMPTY_TIP_PLACEHOLDER_SHA
                    and self.schema_domain != "ledger"
                    and not _safe_compare_hex(sha256_bytes(cur_raw), hwm_anchor[2])
                ):
                    raise ValueError(
                        "CORRUPTED_STATE_ON_DISK: on-disk state.bin tip diverges from HWM anchor."
                    )
                if new_epoch < cur_epoch:
                    raise ValueError(
                        f"ANTI_ROLLBACK_VIOLATION: commit epoch {new_epoch} < committed epoch {cur_epoch}."
                    )
                if new_epoch == cur_epoch:
                    if img_bytes != cur_raw:
                        raise ValueError(
                            f"ANTI_ROLLBACK_VIOLATION: conflicting payload for already-committed epoch {new_epoch}."
                        )
                    self._advance_hwm_anchor_locked(cur_epoch, cur_epoch, resolved_tip)
                    return img_sha

            is_genesis = hwm_anchor is None and not self.state_path.exists() and not self.hwm_path.exists()
            self._atomic_write_replace(self.wal_path, self.wal_tmp, wal_rec)
            try:
                self._advance_hwm_anchor_locked(
                    new_epoch,
                    new_epoch,
                    resolved_tip,
                    allow_missing_ext_on_genesis=is_genesis,
                )
            except Exception:
                # Pre-commit failure (ValueError, ExternalAnchorError, OSError, etc.) before advancing HWM:
                # clean uncommitted wal.log ONLY if we positively confirm the anchor did NOT advance (`W2-07-S04-F06`).
                _unknown = object()
                cur_after: Any = _unknown
                try:
                    cur_after = self._read_hwm_anchor_locked(
                        fail_on_corrupt=False,
                        allow_missing_ext_on_genesis=is_genesis,
                    )
                except Exception:
                    cur_after = _unknown
                if cur_after is not _unknown and cur_after == hwm_anchor:
                    self._unlink_safe(self.wal_path)
                    _fsync_dir_if_posix(self.work_dir)
                raise
            self._atomic_write_replace(self.state_path, self.state_tmp, img_bytes)
            if self.wal_path.exists():
                self._unlink_safe(self.wal_path)
                _fsync_dir_if_posix(self.work_dir)
            # Post-commit delta GC is best-effort because state.bin & HWM are already durably committed (`W2-07-S04-F02`)
            try:
                self._retire_deltas_up_to_locked(new_epoch)
            except Exception:
                self._delta_tail_cache = None
            self._last_recovery_corrupt = False
            return img_sha

    def _recover_locked(
        self,
        *,
        pre_apply_validator: Optional[Callable[[int, bytes], str]] = None,
        pre_apply_anchor_validator: Optional[Callable[[int, bytes, Optional[Tuple[int, int, str]]], str]] = None,
    ) -> Optional[bytes]:
        for pattern in ("wal.tmp*", "state.tmp*", "epoch.hwm.tmp*", "events.wal.tmp*"):
            for junk in list(self.work_dir.glob(pattern)):
                if junk.is_file():
                    self._unlink_safe(junk)

        hwm_existed = self.hwm_path.exists()
        ext_anchor: Optional[Tuple[int, int, str]] = (
            self.external_anchor.read_anchor(self._store_key) if self.external_anchor is not None else None
        )
        # Pre-decision genesis crash under external anchor (`W2-07-S05-F02`, `W5-02-S05-F03`):
        # wal.log and/or events.wal was staged before the very first external anchor publish
        # (no state.bin, epoch.hwm, or external anchor).
        if (
            self.external_anchor is not None
            and ext_anchor is None
            and not self.state_path.exists()
            and not hwm_existed
            and (self.wal_path.exists() or self.delta_path.exists())
        ):
            if self.wal_path.exists():
                self._unlink_safe(self.wal_path)
            if self.delta_path.exists():
                self._unlink_safe(self.delta_path)
            self._delta_tail_cache = None
            _fsync_dir_if_posix(self.work_dir)
            self._last_recovery_corrupt = False
            self._last_hwm_anchor = None
            return None
        hwm_anchor: Optional[Tuple[int, int, str]] = None
        if hwm_existed or self.external_anchor is not None:
            hwm_anchor = self._read_hwm_anchor_locked(fail_on_corrupt=(self.root_credential is not None))
            if hwm_anchor is None and hwm_existed:
                self._last_recovery_corrupt = True
                self._last_hwm_anchor = None
                return None
        self._last_hwm_anchor = hwm_anchor
        hwm_snap_ep = None if hwm_anchor is None else hwm_anchor[0]
        hwm_commit_ep = None if hwm_anchor is None else hwm_anchor[1]
        hwm_tip = "" if hwm_anchor is None else hwm_anchor[2]
        wal_existed = self.wal_path.exists()

        def _run_validator(ep: int, payload: bytes, prev_anchor: Optional[Tuple[int, int, str]]) -> Optional[str]:
            if pre_apply_anchor_validator is not None:
                return pre_apply_anchor_validator(ep, payload, prev_anchor)
            if pre_apply_validator is not None:
                return pre_apply_validator(ep, payload)
            return None

        valid_state_raw: Optional[bytes] = None
        valid_state_epoch: Optional[int] = None
        valid_state_tip: str = ""
        state_existed_corrupt = False
        if self.state_path.exists():
            raw_state = self._read_bytes_safe(self.state_path)
            decoded_state = self._decode_image_for_store(raw_state)
            if decoded_state is not None:
                st_ep, st_payload = decoded_state
                state_ok = True
                # In authenticated mode, commit_image() and _recover_locked() ALWAYS write epoch.hwm strictly
                # BEFORE state.bin. Unconditionally reject bare state.bin without HWM or ahead of HWM (`W01-A02-F01`),
                # and reject state.bin ahead of an authoritative external anchor (`W01-A02-F02`)!
                if self.root_credential is not None and hwm_anchor is None:
                    state_ok = False
                elif self.root_credential is not None and hwm_commit_ep is not None and st_ep > hwm_commit_ep:
                    state_ok = False
                elif ext_anchor is not None and st_ep > ext_anchor[1]:
                    state_ok = False
                elif hwm_snap_ep is not None and st_ep < hwm_snap_ep:
                    state_ok = False
                elif (
                    hwm_snap_ep is not None
                    and hwm_commit_ep == hwm_snap_ep
                    and st_ep == hwm_snap_ep
                    and hwm_tip
                    and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
                    and self.schema_domain != "ledger"
                    and not _safe_compare_hex(sha256_bytes(raw_state), hwm_tip)
                ):
                    state_ok = False
                derived_tip = sha256_bytes(raw_state)
                if state_ok and (pre_apply_anchor_validator is not None or pre_apply_validator is not None):
                    try:
                        val_tip = _run_validator(st_ep, st_payload, hwm_anchor)
                        if isinstance(val_tip, str) and val_tip:
                            derived_tip = val_tip
                    except Exception:
                        state_ok = False
                if state_ok:
                    valid_state_epoch = st_ep
                    valid_state_raw = raw_state
                    valid_state_tip = derived_tip
                else:
                    state_existed_corrupt = True
            else:
                state_existed_corrupt = True

        # Forward-seal local HWM only when valid state advances snap_ep without violating lineage or overwriting delta tips!
        if valid_state_epoch is not None and (hwm_snap_ep is None or valid_state_epoch > hwm_snap_ep):
            next_comm_ep = max(valid_state_epoch, hwm_commit_ep or 0)
            if hwm_commit_ep is not None and valid_state_epoch < hwm_commit_ep:
                # Committed epoch lives ahead in events.wal: NEVER replace hwm_tip with snapshot tip or ''!
                seal_tip = hwm_tip
            elif (
                hwm_commit_ep is not None
                and valid_state_epoch == hwm_commit_ep
                and hwm_tip == self._EMPTY_TIP_PLACEHOLDER_SHA
            ):
                seal_tip = hwm_tip
            elif self.schema_domain != "ledger" or (pre_apply_anchor_validator is not None or pre_apply_validator is not None):
                seal_tip = valid_state_tip
            else:
                seal_tip = hwm_tip if (hwm_commit_ep == next_comm_ep and hwm_tip) else ""
            self._advance_hwm_anchor_locked(
                valid_state_epoch,
                next_comm_ep,
                seal_tip,
                allow_missing_ext_on_genesis=(ext_anchor is None and not self.fail_closed_on_missing_anchor),
                write_external_anchor=(self.external_anchor is None),
            )
            hwm_anchor = self._last_hwm_anchor
            hwm_snap_ep = hwm_anchor[0] if hwm_anchor is not None else valid_state_epoch
            hwm_commit_ep = hwm_anchor[1] if hwm_anchor is not None else next_comm_ep
            hwm_tip = hwm_anchor[2] if hwm_anchor is not None else seal_tip

        if wal_existed:
            raw_wal = self._read_bytes_safe(self.wal_path)
            parsed_wal = self._parse_wal_for_store(raw_wal)
            if parsed_wal is not None:
                wal_tx_id, committed_img = parsed_wal
                decoded_wal = self._decode_image_for_store(committed_img)
                if decoded_wal is not None and wal_tx_id == decoded_wal[0]:
                    wal_epoch, wal_payload = decoded_wal
                    wal_ok = True
                    # ExternalAnchorBackend ('Wall F3', Lean Law 5 hwm_crash_dichotomy_exact):
                    # When an external monotonic anchor is authoritative, an uncommitted .prepared wal.log
                    # strictly ahead of the external anchor was NOT decided -> discard it without advancing anchor!
                    if ext_anchor is not None and wal_epoch > ext_anchor[1]:
                        wal_ok = False
                    elif hwm_commit_ep is not None and wal_epoch < hwm_commit_ep:
                        # Reject intermediate-epoch WAL rollback below committed HWM (`W01-A02-F04`)
                        wal_ok = False
                    elif hwm_snap_ep is not None and wal_epoch < hwm_snap_ep:
                        wal_ok = False
                    elif (
                        hwm_commit_ep is not None
                        and wal_epoch == hwm_commit_ep
                        and hwm_tip
                        and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
                        and self.schema_domain != "ledger"
                        and not _safe_compare_hex(sha256_bytes(committed_img), hwm_tip)
                    ):
                        wal_ok = False
                    elif (
                        self.schema_domain == "ledger"
                        and pre_apply_anchor_validator is None
                        and pre_apply_validator is None
                        and hwm_tip
                        and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
                    ):
                        # Refuse unvalidated ledger-domain WAL promotion without pre_apply_anchor_validator (`W1-11-S06-F03`)
                        wal_ok = False
                    wal_tip = sha256_bytes(committed_img)
                    if wal_ok and (pre_apply_anchor_validator is not None or pre_apply_validator is not None):
                        try:
                            val_tip = _run_validator(wal_epoch, wal_payload, hwm_anchor)
                            if isinstance(val_tip, str) and val_tip:
                                wal_tip = val_tip
                        except Exception:
                            wal_ok = False
                    if wal_ok and (valid_state_epoch is None or wal_epoch > valid_state_epoch):
                        # Seal epoch.hwm DURABLY BEFORE replacing state.bin and BEFORE unlinking wal.log!
                        if hwm_snap_ep is None or wal_epoch >= hwm_snap_ep:
                            next_comm_ep = max(wal_epoch, hwm_commit_ep or 0)
                            if hwm_commit_ep is not None and wal_epoch < hwm_commit_ep:
                                # Preserve committed delta tip at hwm_commit_ep — NEVER pair wal_tip with hwm_commit_ep!
                                seal_tip = hwm_tip
                            elif (
                                hwm_commit_ep is not None
                                and wal_epoch == hwm_commit_ep
                                and hwm_tip == self._EMPTY_TIP_PLACEHOLDER_SHA
                            ):
                                # Preserve placeholder tip published for commit_image(..., tip_digest="") under ExternalAnchor (`W5-02-S05-F02`).
                                seal_tip = hwm_tip
                            elif self.schema_domain != "ledger" or (
                                pre_apply_anchor_validator is not None or pre_apply_validator is not None
                            ):
                                seal_tip = wal_tip
                            else:
                                seal_tip = hwm_tip if (hwm_commit_ep == next_comm_ep and hwm_tip) else ""
                            self._advance_hwm_anchor_locked(
                                wal_epoch,
                                next_comm_ep,
                                seal_tip,
                                allow_missing_ext_on_genesis=(ext_anchor is None and not self.fail_closed_on_missing_anchor),
                                write_external_anchor=(self.external_anchor is None),
                            )
                            hwm_anchor = self._last_hwm_anchor
                            hwm_snap_ep = hwm_anchor[0] if hwm_anchor is not None else wal_epoch
                            hwm_commit_ep = hwm_anchor[1] if hwm_anchor is not None else next_comm_ep
                            hwm_tip = hwm_anchor[2] if hwm_anchor is not None else seal_tip
                        self._atomic_write_replace(self.state_path, self.state_tmp, committed_img)
                        valid_state_raw = committed_img
                        valid_state_epoch = wal_epoch
                        state_existed_corrupt = False
                    elif wal_ok and wal_epoch == valid_state_epoch and committed_img == valid_state_raw:
                        pass
            # Only unlink wal.log when recovery succeeded (valid_state_raw is not None) or WAL bytes were genuinely torn/invalid.
            # Preserve an unvalidated ledger-domain wal.log if no validator was passed so TwoWorldLedger.load() can validate it.
            ledger_deferred = (
                self.schema_domain == "ledger"
                and pre_apply_anchor_validator is None
                and pre_apply_validator is None
                and parsed_wal is not None
                and hwm_tip
                and hwm_tip != self._EMPTY_TIP_PLACEHOLDER_SHA
            )
            if (valid_state_raw is not None or parsed_wal is None) and not ledger_deferred:
                self._unlink_safe(self.wal_path)
                _fsync_dir_if_posix(self.work_dir)

        self._last_recovery_corrupt = valid_state_raw is None and (
            state_existed_corrupt or hwm_existed or (hwm_anchor is not None)
        )
        return valid_state_raw

    def recover(
        self,
        *,
        pre_apply_validator: Optional[Callable[[int, bytes], str]] = None,
        pre_apply_anchor_validator: Optional[Callable[[int, bytes, Optional[Tuple[int, int, str]]], str]] = None,
    ) -> Optional[bytes]:
        """Fail-closed monotonic crash recovery with optional pre-apply caller/lineage validation."""
        with self._exclusive_store_lock():
            return self._recover_locked(
                pre_apply_validator=pre_apply_validator,
                pre_apply_anchor_validator=pre_apply_anchor_validator,
            )


class TwoWorldLedger:
    """Unified Plane-1 Two-World Ledger enforcing `D_audit ->> D_serve` separation.

    Serialized via an internal reentrant write lock (`self._lock`, acquired strictly before
    `AtomicWALStore._lock`) so event sequencing, C* updates, `_tx_counter` assignment, and WAL
    commits execute atomically without torn hash chains or cross-thread rollback clobbering.
    """

    def __init__(
        self,
        root_credential: Optional[RootCredential] = None,
        wal_dir: Optional[Path | str] = None,
        *,
        wal_checkpoint_interval: int = 64,
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
    ) -> None:
        self._lock: threading.RLock = threading.RLock()
        self.root_credential: RootCredential = root_credential or RootCredential.generate()
        self.cstar: CStarTwoPhaseSemilattice = CStarTwoPhaseSemilattice()
        self.events: List[LedgerEvent] = []
        self.live_payload_digests: Dict[str, str] = {}
        self.skill_tiers: Dict[str, str] = {}
        self.skill_unlock_cycles: Dict[str, int] = {}
        self.skill_pinned_epochs: Dict[str, int] = {}
        self.consolidated_skills: Set[str] = set()
        self.quarantined_skills: Set[str] = set()
        self.used_consent_tokens: Set[str] = set()
        self.sleep_cycle: int = 0
        self.sleep_quarantine_count: int = 0
        self.rejection_tick_count: int = 0
        self._external_anchor: Optional[ExternalAnchorBackend] = external_anchor
        self._fail_closed_on_missing_anchor: bool = (
            (external_anchor is not None)
            if fail_closed_on_missing_anchor is None
            else bool(fail_closed_on_missing_anchor)
        )
        self.wal: Optional[AtomicWALStore] = (
            AtomicWALStore(
                wal_dir,
                root_credential=self.root_credential,
                schema_domain="ledger",
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=self._fail_closed_on_missing_anchor,
            )
            if wal_dir is not None
            else None
        )
        self._tx_counter: int = 0
        self._snapshot_tx_epoch: int = 0
        self._wal_checkpoint_interval: int = _require_strict_int(
            wal_checkpoint_interval, "wal_checkpoint_interval", min_value=1
        )
        self._events_since_checkpoint: int = 0
        self._wal_indeterminate: bool = False

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            state = dict(self.__dict__)
            state.pop("_lock", None)
            return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()
        if not hasattr(self, "quarantined_skills"):
            self.quarantined_skills = set()
        if not hasattr(self, "_external_anchor"):
            self._external_anchor = None
        if not hasattr(self, "_fail_closed_on_missing_anchor"):
            self._fail_closed_on_missing_anchor = False

    def _check_not_indeterminate_locked(self) -> None:
        if self._wal_indeterminate:
            raise RuntimeError(
                "LEDGER_WAL_INDETERMINATE: a previous durable WAL write failed ambiguously; "
                "reload TwoWorldLedger.load() from disk before issuing further mutations."
            )

    def _reconcile_from_wal_after_write_error_locked(self, snap: Dict[str, Any]) -> None:
        """After an exception during durable WAL write, recover from disk rather than rolling RAM behind disk."""
        if self.wal is None:
            self._restore_state(snap)
            return
        try:
            recovered = TwoWorldLedger.load(
                self.wal.work_dir,
                root_credential=self.root_credential,
                wal_checkpoint_interval=self._wal_checkpoint_interval,
                external_anchor=self._external_anchor,
                fail_closed_on_missing_anchor=self._fail_closed_on_missing_anchor,
            )
            self._adopt_state_from_locked(recovered)
            self._wal_indeterminate = False
        except Exception:
            # Disk state could not be unambiguously reconciled; fence handle until explicit reload.
            self._wal_indeterminate = True

    def _adopt_state_from_locked(self, other: "TwoWorldLedger") -> None:
        # Mutate self.cstar IN PLACE under self.cstar._lock — NEVER replace self.cstar reference!
        self.cstar.copy_from_in_place(other.cstar)
        self.events = list(other.events)
        self.live_payload_digests = dict(other.live_payload_digests)
        self.skill_tiers = dict(other.skill_tiers)
        self.skill_unlock_cycles = dict(other.skill_unlock_cycles)
        self.skill_pinned_epochs = dict(other.skill_pinned_epochs)
        self.consolidated_skills = set(other.consolidated_skills)
        self.quarantined_skills = set(other.quarantined_skills)
        self.used_consent_tokens = set(other.used_consent_tokens)
        self.sleep_cycle = int(other.sleep_cycle)
        self.sleep_quarantine_count = int(other.sleep_quarantine_count)
        self.rejection_tick_count = int(other.rejection_tick_count)
        self._tx_counter = int(other._tx_counter)
        self._snapshot_tx_epoch = int(other._snapshot_tx_epoch)
        self._events_since_checkpoint = int(other._events_since_checkpoint)

    def _append_event(
        self,
        event_type: str,
        skill_id: str,
        role_key: Optional[str],
        payload_sha256: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[LedgerEvent, bool]:
        """Append one event and persist to WAL if configured. Returns `(ev, wal_write_attempted)`."""
        seq = len(self.events)
        prev_hash = self.events[-1].entry_hash if self.events else GENESIS_HASH
        # Detach & normalize metadata reserving 3 levels for event + delta/snapshot envelope (kills W01-A04-R2-F02!)
        meta = sanitize_for_json(metadata or {}, max_depth=DEFAULT_MAX_JSON_DEPTH - 3)
        entry_hash = LedgerEvent.compute_hash(
            seq=seq,
            event_type=event_type,
            skill_id=skill_id,
            role_key=role_key,
            payload_sha256=payload_sha256,
            prev_hash=prev_hash,
            metadata=meta,
        )
        event_mac = self.root_credential.sign_event_hash(entry_hash)
        ev = LedgerEvent(
            seq=seq,
            event_type=event_type,
            skill_id=skill_id,
            role_key=role_key,
            payload_sha256=payload_sha256,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            metadata=meta,
            event_mac=event_mac,
        )
        self.events.append(ev)
        wal_attempted = False
        if self.wal is not None:
            if (
                len(self.events) <= 8
                or self._events_since_checkpoint >= self._wal_checkpoint_interval
            ):
                # Preflight serialized snapshot byte cap BEFORE WAL write (`W2-05-S06-F06`)
                next_tx_preview = int(self._tx_counter) + 1
                state_preview = self.serialize_state(tx_counter_override=next_tx_preview)
                if len(state_preview) > DEFAULT_MAX_JSON_BYTES:
                    raise ValueError(
                        f"WAL_PAYLOAD_TOO_LARGE: serialized ledger snapshot ({len(state_preview)} B) exceeds "
                        f"DEFAULT_MAX_JSON_BYTES ({DEFAULT_MAX_JSON_BYTES} B)."
                    )
                wal_attempted = True
                self._persist_locked(wal_dir=None, _pre_serialized=state_preview)
            else:
                next_tx = int(self._tx_counter) + 1
                ev_dict = ev.to_dict()
                delta_unsigned = {"schema_domain": "ledger_delta", "tx_id": next_tx, "event": ev_dict}
                delta_mac = self.root_credential.sign_domain_state(
                    "ledger_delta", canonical_json_bytes(delta_unsigned)
                )
                delta_payload = canonical_json_bytes({**delta_unsigned, "delta_mac": delta_mac})
                if len(delta_payload) > DEFAULT_MAX_JSON_BYTES:
                    raise ValueError(
                        f"WAL_PAYLOAD_TOO_LARGE: serialized ledger delta ({len(delta_payload)} B) exceeds "
                        f"DEFAULT_MAX_JSON_BYTES ({DEFAULT_MAX_JSON_BYTES} B)."
                    )
                self._tx_counter = next_tx
                wal_attempted = True
                self.wal.append_delta_frame(
                    ev.seq,
                    self._tx_counter,
                    delta_payload,
                    snapshot_epoch=self._snapshot_tx_epoch,
                    tip_digest=ev.entry_hash,
                )
                self._events_since_checkpoint += 1
        return ev, wal_attempted

    def _snapshot_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cstar": self.cstar.to_dict(),
                "events_len": len(self.events),
                "live_payload_digests": dict(self.live_payload_digests),
                "skill_tiers": dict(self.skill_tiers),
                "skill_unlock_cycles": dict(self.skill_unlock_cycles),
                "skill_pinned_epochs": dict(self.skill_pinned_epochs),
                "consolidated_skills": set(self.consolidated_skills),
                "quarantined_skills": set(self.quarantined_skills),
                "used_consent_tokens": set(self.used_consent_tokens),
                "sleep_cycle": self.sleep_cycle,
                "sleep_quarantine_count": self.sleep_quarantine_count,
                "rejection_tick_count": self.rejection_tick_count,
                "tx_counter": self._tx_counter,
                "snapshot_tx_epoch": self._snapshot_tx_epoch,
                "events_since_checkpoint": self._events_since_checkpoint,
            }

    def _restore_state(
        self,
        snap: Dict[str, Any],
        *,
        exclude_tombstones: Sequence[str] = (),
        exclude_graduations: Sequence[str] = (),
        exclude_tombstoned_roles: Sequence[str] = (),
    ) -> None:
        restored_cstar = CStarTwoPhaseSemilattice.from_dict(snap["cstar"])
        excl_tomb = set(exclude_tombstones)
        excl_grad = set(exclude_graduations)
        excl_roles = set(exclude_tombstoned_roles)
        with self._lock:
            with self.cstar._lock:
                # Preserve monotonically added external tombstones / graduations while excluding the failed op's own pending mutations (`W2-07-S04-F07`)!
                ext_tomb = (self.cstar.tombstoned_skills - restored_cstar.tombstoned_skills) - excl_tomb
                ext_grad = (self.cstar.graduated_skills - restored_cstar.graduated_skills) - excl_grad
                ext_tomb_roles = (self.cstar.tombstoned_roles - restored_cstar.tombstoned_roles) - excl_roles
                self.cstar.enrolled_ever = restored_cstar.enrolled_ever
                self.cstar.active_skills = restored_cstar.active_skills
                self.cstar.tombstoned_skills = restored_cstar.tombstoned_skills
                self.cstar.graduated_skills = restored_cstar.graduated_skills
                self.cstar.role_owners = restored_cstar.role_owners
                self.cstar.skill_roles = restored_cstar.skill_roles
                self.cstar.tombstoned_roles = restored_cstar.tombstoned_roles
                self.cstar.sticky_refused_skills = restored_cstar.sticky_refused_skills
                self.cstar.refused_history = restored_cstar.refused_history
                self.cstar.role_claims = {k: set(v) for k, v in restored_cstar.role_claims.items()}
                # Re-apply any externally recorded monotonic tombstones/graduations
                for sid in ext_tomb:
                    self.cstar.tombstoned_skills.add(sid)
                    self.cstar.sticky_refused_skills.discard(sid)
                    self.cstar.active_skills.discard(sid)
                    rk = self.cstar.skill_roles.pop(sid, None)
                    if rk is not None:
                        self.cstar.tombstoned_roles.add(rk)
                        if self.cstar.role_owners.get(rk) == sid:
                            del self.cstar.role_owners[rk]
                for sid in ext_grad:
                    self.cstar.graduated_skills.add(sid)
                    self.cstar.sticky_refused_skills.discard(sid)
                    self.cstar.active_skills.discard(sid)
                    rk = self.cstar.skill_roles.pop(sid, None)
                    if rk is not None:
                        self.cstar.tombstoned_roles.add(rk)
                        if self.cstar.role_owners.get(rk) == sid:
                            del self.cstar.role_owners[rk]
                for rk in ext_tomb_roles:
                    self.cstar.tombstoned_roles.add(rk)
                    owner = self.cstar.role_owners.pop(rk, None)
                    if owner is not None:
                        self.cstar.active_skills.discard(owner)
                        self.cstar.skill_roles.pop(owner, None)
                self.cstar._revision += 1
            del self.events[snap["events_len"] :]
            self.live_payload_digests = dict(snap["live_payload_digests"])
            self.skill_tiers = dict(snap["skill_tiers"])
            self.skill_unlock_cycles = dict(snap["skill_unlock_cycles"])
            self.skill_pinned_epochs = dict(snap["skill_pinned_epochs"])
            self.consolidated_skills = set(snap["consolidated_skills"])
            self.quarantined_skills = set(snap.get("quarantined_skills", ()))
            self.used_consent_tokens = set(snap["used_consent_tokens"])
            self.sleep_cycle = int(snap["sleep_cycle"])
            self.sleep_quarantine_count = int(snap["sleep_quarantine_count"])
            self.rejection_tick_count = int(snap["rejection_tick_count"])
            self._tx_counter = int(snap["tx_counter"])
            self._snapshot_tx_epoch = int(snap["snapshot_tx_epoch"])
            self._events_since_checkpoint = int(snap["events_since_checkpoint"])

    @staticmethod
    def _validate_skill_ids_batch(skill_ids: Sequence[str], name: str = "skill_ids") -> List[str]:
        if isinstance(skill_ids, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"{name} must be a sequence of skill_id strings, not bare {type(skill_ids).__name__}.")
        items = list(skill_ids)
        return sorted(set(_guards_require_utf8_str(s, f"{name}[]", allow_empty=False) for s in items))

    def enroll_skill(
        self,
        skill_id: str,
        payload_sha256: str,
        role_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        tier: RevocabilityTier | str = RevocabilityTier.TIME_LOCKED,
        unlock_cycle: int = 0,
        pinned_epoch_id: int = 0,
    ) -> Tuple[bool, str, LedgerEvent]:
        """Enroll a skill in D_audit atomically; rejected attempts increment a content-independent tick."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        psha = _guards_require_utf8_str(payload_sha256, "payload_sha256", allow_empty=False)
        rk = None if role_key is None else _guards_require_utf8_str(role_key, "role_key", allow_empty=False)
        tier_enum = RevocabilityTier(tier)
        unlock_c = _require_strict_int(unlock_cycle, "unlock_cycle", min_value=0)
        pinned_ep = _require_strict_int(pinned_epoch_id, "pinned_epoch_id", min_value=0)
        clean_user_meta: Optional[Dict[str, Any]] = None
        if metadata is not None:
            if not isinstance(metadata, collections.abc.Mapping):
                raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}.")
            # Reserve 4 nesting levels for user_meta -> event.metadata -> events[] -> snapshot envelope!
            clean_user_meta = sanitize_for_json(metadata, max_depth=DEFAULT_MAX_JSON_DEPTH - 4)

        with self._lock:
            self._check_not_indeterminate_locked()
            snap = self._snapshot_state()
            wal_attempted = False
            try:
                admitted, reason = self.cstar.enroll(sid, role_key=rk)
                resolved_role = rk if rk is not None else f"skill_role:{sid}"
                if admitted:
                    self.live_payload_digests[sid] = psha
                    self.skill_tiers[sid] = tier_enum.value
                    self.skill_unlock_cycles[sid] = unlock_c
                    self.skill_pinned_epochs[sid] = pinned_ep
                    ev_meta: Dict[str, Any] = {
                        "reason": reason,
                        "tier": tier_enum.value,
                        "unlock_cycle": unlock_c,
                        "pinned_epoch_id": pinned_ep,
                    }
                    if clean_user_meta is not None:
                        ev_meta["user_meta"] = clean_user_meta
                    wal_attempted_box: List[bool] = [False]
                    ev, wal_attempted = self._append_event(
                        event_type="ENROLL",
                        skill_id=sid,
                        role_key=resolved_role,
                        payload_sha256=psha,
                        metadata=ev_meta,
                    )
                    wal_attempted_box[0] = wal_attempted
                    return True, reason, ev

                self.rejection_tick_count += 1
                ev, wal_attempted = self._append_event(
                    event_type="ROLE_REFUSE",
                    skill_id=sid,
                    role_key=resolved_role,
                    payload_sha256=sha256_bytes(b"CONTENT_INDEPENDENT_REJECTION"),
                    metadata={"reason": reason, "rejection_tick": self.rejection_tick_count},
                )
                return False, reason, ev
            except Exception as exc:
                if wal_attempted or (self.wal is not None and not str(exc).startswith("WAL_PAYLOAD_TOO_LARGE")):
                    self._reconcile_from_wal_after_write_error_locked(snap)
                else:
                    self._restore_state(snap)
                raise

    def excise_skill(self, skill_id: str) -> LedgerEvent:
        """Excise `skill_id` atomically (idempotent if already tombstoned), preserving pinned_epoch_id metadata."""
        sid = _guards_require_utf8_str(skill_id, "skill_id", allow_empty=False)
        with self._lock:
            self._check_not_indeterminate_locked()
            if sid in self.consolidated_skills or sid in self.cstar.graduated_skills:
                raise ValueError(
                    f"CANNOT_EXCISE_GRADUATED_CLASS_W_SKILL: {sid!r} was already irreversibly consolidated into Class-W."
                )
            # Idempotent return of existing EXCISE event for already-tombstoned skills (`W2-07-S04-F04`)
            if sid in self.cstar.tombstoned_skills:
                for prev_ev in reversed(self.events):
                    if prev_ev.event_type == "EXCISE" and prev_ev.skill_id == sid:
                        return prev_ev
            snap = self._snapshot_state()
            wal_attempted = False
            prev_role = self.cstar.skill_roles.get(sid)
            try:
                pinned_ep = self.skill_pinned_epochs.get(sid)
                enrolled_user_meta: Optional[Any] = None
                for prev_ev in reversed(self.events):
                    if prev_ev.event_type == "ENROLL" and prev_ev.skill_id == sid:
                        if "user_meta" in prev_ev.metadata:
                            enrolled_user_meta = sanitize_for_json(prev_ev.metadata["user_meta"])
                        break
                was_active = self.cstar.excise(sid)
                self.live_payload_digests.pop(sid, None)
                self.skill_tiers.pop(sid, None)
                self.skill_unlock_cycles.pop(sid, None)
                self.skill_pinned_epochs.pop(sid, None)
                ex_meta: Dict[str, Any] = {"was_active": was_active}
                if pinned_ep is not None:
                    ex_meta["pinned_epoch_id"] = int(pinned_ep)
                if enrolled_user_meta is not None:
                    ex_meta["enrolled_user_meta"] = enrolled_user_meta
                ev, wal_attempted = self._append_event(
                    event_type="EXCISE",
                    skill_id=sid,
                    role_key=prev_role,
                    payload_sha256=sha256_bytes(f"excise:{sid}".encode("utf-8")),
                    metadata=ex_meta,
                )
                return ev
            except Exception as exc:
                if wal_attempted or (self.wal is not None and not str(exc).startswith("WAL_PAYLOAD_TOO_LARGE")):
                    self._reconcile_from_wal_after_write_error_locked(snap)
                else:
                    self._restore_state(
                        snap,
                        exclude_tombstones=(sid,),
                        exclude_tombstoned_roles=((prev_role,) if prev_role is not None else ()),
                    )
                raise

    @staticmethod
    def _compute_consolidation_consent_payload(
        *,
        sleep_cycle: int,
        chain_tip: str,
        canonical_ids: List[str],
        class_w_digest: str,
        graduate_from_revocable: bool,
    ) -> str:
        return sha256_bytes(
            canonical_json_bytes(
                {
                    "sleep_cycle": int(sleep_cycle),
                    "chain_tip": chain_tip,
                    "mature_ids": canonical_ids,
                    "class_w_digest": class_w_digest,
                    "graduate_from_revocable": bool(graduate_from_revocable),
                }
            )
        )

    def consolidation_consent_payload(
        self,
        skill_ids: Sequence[str],
        class_w_digest: str,
        *,
        graduate_from_revocable: bool = False,
    ) -> str:
        """Compute canonical consolidation consent digest bound to `(mature_ids, class_w_digest,
        sleep_cycle, chain_tip, graduate_from_revocable)`."""
        canonical_ids = self._validate_skill_ids_batch(skill_ids, "skill_ids")
        cw_dig = _guards_require_utf8_str(class_w_digest, "class_w_digest", allow_empty=False)
        with self._lock:
            self._check_not_indeterminate_locked()
            chain_tip = self.events[-1].entry_hash if self.events else GENESIS_HASH
            return self._compute_consolidation_consent_payload(
                sleep_cycle=int(self.sleep_cycle),
                chain_tip=chain_tip,
                canonical_ids=canonical_ids,
                class_w_digest=cw_dig,
                graduate_from_revocable=bool(graduate_from_revocable),
            )

    def record_consolidation(
        self,
        skill_ids: Sequence[str],
        consent_token: Optional[str],
        class_w_digest: str,
        *,
        graduate_from_revocable: bool = False,
    ) -> LedgerEvent:
        """Record an irreversible Class-W sleep consolidation gated by RootCredential consent."""
        canonical_ids = self._validate_skill_ids_batch(skill_ids, "skill_ids")
        if not canonical_ids:
            raise ValueError("Cannot consolidate an empty skill set.")
        cw_dig = _guards_require_utf8_str(class_w_digest, "class_w_digest", allow_empty=False)
        with self._lock:
            self._check_not_indeterminate_locked()
            for sid in canonical_ids:
                if sid in self.quarantined_skills:
                    raise PermissionError(
                        f"QUARANTINED_SKILL_CANNOT_CONSOLIDATE: {sid!r} was quarantined by a prior sleep-drift gate."
                    )
                if sid in self.consolidated_skills or sid in self.cstar.graduated_skills:
                    raise ValueError(f"Skill {sid!r} was already consolidated into Class-W.")
                if not self.cstar.is_live(sid):
                    raise ValueError(f"Skill {sid!r} is not live (active & untombstoned); cannot consolidate.")
            token_digest = (
                sha256_bytes(consent_token.encode("ascii"))
                if _is_valid_hex_str(consent_token, expected_len=64)
                else ""
            )
            if isinstance(consent_token, str) and (
                consent_token in self.used_consent_tokens
                or (bool(token_digest) and token_digest in self.used_consent_tokens)
            ):
                raise PermissionError("REPLAY_DETECTED: consent token for consolidate_to_class_w was already consumed.")
            payload_digest = self.consolidation_consent_payload(
                canonical_ids,
                cw_dig,
                graduate_from_revocable=graduate_from_revocable,
            )
            consent_ok = self.root_credential.verify_consent_token(
                "consolidate_to_class_w", payload_digest, consent_token
            )
            for sid in canonical_ids:
                if sid not in self.skill_tiers or sid not in self.skill_unlock_cycles:
                    raise PermissionError(
                        f"Irreversible consolidate_to_class_w blocked for {sid!r}: missing tier/unlock_cycle metadata (fail-closed)."
                    )
                tier_val = self.skill_tiers[sid]
                unlock_cyc = self.skill_unlock_cycles[sid]
                ok, reason = can_graduate_to_class_w(
                    current_cycle=self.sleep_cycle,
                    tier=tier_val,
                    unlock_cycle=unlock_cyc,
                    consent_valid=consent_ok,
                )
                if not ok:
                    raise PermissionError(
                        f"Irreversible consolidate_to_class_w blocked for {sid!r}: {reason}"
                    )
            if not consent_ok or not isinstance(consent_token, str):
                raise PermissionError(
                    "Invalid or missing root consent token for irreversible consolidate_to_class_w."
                )
            snap = self._snapshot_state()
            wal_attempted = False
            pending_grad_roles: List[str] = []
            try:
                self.used_consent_tokens.add(token_digest)
                self.consolidated_skills.update(canonical_ids)
                self.sleep_cycle += 1
                if graduate_from_revocable:
                    for sid in canonical_ids:
                        rk_g = self.cstar.skill_roles.get(sid)
                        if rk_g is not None:
                            pending_grad_roles.append(rk_g)
                        self.cstar.graduate_to_class_w(sid)
                        self.live_payload_digests.pop(sid, None)
                        self.skill_tiers.pop(sid, None)
                        self.skill_unlock_cycles.pop(sid, None)
                        self.skill_pinned_epochs.pop(sid, None)
                ev, wal_attempted = self._append_event(
                    event_type="CONSOLIDATE",
                    skill_id=",".join(canonical_ids),
                    role_key=None,
                    payload_sha256=payload_digest,
                    metadata={
                        "mature_ids": canonical_ids,
                        "class_w_digest": cw_dig,
                        "sleep_cycle": self.sleep_cycle,
                        "graduated_from_revocable": bool(graduate_from_revocable),
                        "consent_token_digest": token_digest,
                    },
                )
                return ev
            except Exception as exc:
                if wal_attempted or (self.wal is not None and not str(exc).startswith("WAL_PAYLOAD_TOO_LARGE")):
                    self._reconcile_from_wal_after_write_error_locked(snap)
                else:
                    self._restore_state(
                        snap,
                        exclude_graduations=(canonical_ids if graduate_from_revocable else ()),
                        exclude_tombstoned_roles=pending_grad_roles,
                    )
                raise

    def record_sleep_quarantine(
        self,
        skill_ids: Sequence[str],
        attempted_cycle: int,
        cumulative_drift: float,
        max_drift_limit: float,
        *,
        consumed_token_digest: Optional[str] = None,
    ) -> LedgerEvent:
        """Record a fail-closed Class-W sleep quarantine event in D_audit (0 mutation in D_serve)."""
        cyc_i = _require_strict_int(attempted_cycle, "attempted_cycle", min_value=0)
        cum_f = _guards_require_finite_float(cumulative_drift, "cumulative_drift")
        lim_f = _guards_require_finite_float(max_drift_limit, "max_drift_limit")
        canonical_ids = self._validate_skill_ids_batch(skill_ids, "skill_ids")
        if consumed_token_digest is not None:
            if not _is_valid_hex_str(consumed_token_digest, expected_len=64):
                raise ValueError("consumed_token_digest must be a valid 64-char ASCII hex digest.")
        with self._lock:
            self._check_not_indeterminate_locked()
            if consumed_token_digest is not None and consumed_token_digest in self.used_consent_tokens:
                raise PermissionError(
                    "REPLAY_DETECTED: consumed_token_digest was already recorded in used_consent_tokens."
                )
            snap = self._snapshot_state()
            wal_attempted = False
            try:
                self.sleep_quarantine_count += 1
                self.quarantined_skills.update(canonical_ids)
                meta: Dict[str, Any] = {
                    "skill_ids": list(canonical_ids),
                    "attempted_cycle": cyc_i,
                    "cumulative_drift": round(cum_f, 8),
                    "max_drift_limit": round(lim_f, 8),
                    "sleep_quarantine_count": int(self.sleep_quarantine_count),
                }
                if consumed_token_digest is not None:
                    self.used_consent_tokens.add(consumed_token_digest)
                    meta["consent_token_digest"] = consumed_token_digest
                ev, wal_attempted = self._append_event(
                    event_type="SLEEP_QUARANTINE",
                    skill_id=",".join(canonical_ids),
                    role_key=None,
                    payload_sha256=sha256_bytes(b"SLEEP_DRIFT_QUARANTINED"),
                    metadata=meta,
                )
                return ev
            except Exception as exc:
                if wal_attempted or (self.wal is not None and not str(exc).startswith("WAL_PAYLOAD_TOO_LARGE")):
                    self._reconcile_from_wal_after_write_error_locked(snap)
                else:
                    self._restore_state(snap)
                raise

    def snapshot_projection_inputs(self) -> Tuple[int, int, str, str, FrozenSet[str], Dict[str, str]]:
        """Atomically capture all D_audit -> D_serve projection inputs under one lock & indeterminate fence."""
        with self._lock:
            self._check_not_indeterminate_locked()
            _rev, live_set, live_roles = self.cstar.snapshot_live_roles()
            live_sorted = sorted(live_set)
            manifest = {
                "live_skills": live_sorted,
                "live_payload_digests": {
                    sid: self.live_payload_digests[sid] for sid in live_sorted if sid in self.live_payload_digests
                },
            }
            s_dig = sha256_bytes(canonical_json_bytes(manifest))
            chain_tip = self.events[-1].entry_hash if self.events else GENESIS_HASH
            return int(self._tx_counter), int(self.sleep_cycle), chain_tip, s_dig, live_set, live_roles

    def project_serve_manifest(self) -> Dict[str, Any]:
        """Pure `D_serve` projection: canonical sorted live skills and payload digests ONLY."""
        with self._lock:
            self._check_not_indeterminate_locked()
            live = sorted(self.cstar.project_to_serve())
            return {
                "live_skills": live,
                "live_payload_digests": {
                    sid: self.live_payload_digests[sid] for sid in live if sid in self.live_payload_digests
                },
            }

    def serve_digest(self) -> str:
        """SHA-256 of the serving projection `D_serve` (Hot == Cold invariant!)."""
        return sha256_bytes(canonical_json_bytes(self.project_serve_manifest()))

    def audit_digest(self) -> str:
        """SHA-256 of the full `D_audit` state (chain tip + C* tombstones + consolidation log)."""
        with self._lock:
            self._check_not_indeterminate_locked()
            return sha256_bytes(
                canonical_json_bytes(
                    {
                        "chain_tip": self.events[-1].entry_hash if self.events else GENESIS_HASH,
                        "event_count": len(self.events),
                        "cstar": self.cstar.to_dict(),
                        "consolidated_skills": sorted(self.consolidated_skills),
                        "quarantined_skills": sorted(self.quarantined_skills),
                        "sleep_cycle": self.sleep_cycle,
                        "rejection_tick_count": self.rejection_tick_count,
                    }
                )
            )

    def _verify_consolidate_event_crypto(
        self,
        *,
        ev: LedgerEvent,
        prev_hash: str,
        sleep_cycle_before: int,
        mature_ids: List[str],
        grad: bool,
    ) -> Tuple[bool, str]:
        meta = ev.metadata or {}
        cw_dig = meta.get("class_w_digest")
        if not isinstance(cw_dig, str) or not cw_dig:
            return False, ""
        try:
            expected_payload_dig = self._compute_consolidation_consent_payload(
                sleep_cycle=sleep_cycle_before,
                chain_tip=prev_hash,
                canonical_ids=mature_ids,
                class_w_digest=cw_dig,
                graduate_from_revocable=grad,
            )
            if not _safe_compare_hex(expected_payload_dig, ev.payload_sha256, expected_len=64):
                return False, ""
            expected_tok = self.root_credential.issue_consent_token("consolidate_to_class_w", expected_payload_dig)
            expected_tok_dig = sha256_bytes(expected_tok.encode("ascii"))
        except (TypeError, ValueError):
            return False, ""
        tok_dig = meta.get("consent_token_digest")
        if not _safe_compare_hex(expected_tok_dig, tok_dig, expected_len=64):
            return False, ""
        return True, str(tok_dig)

    def verify_chain(self) -> bool:
        """Cryptographically audit every SHA-256 link, per-event RootCredential HMAC, CONSOLIDATE
        consent token digest, and full chronological event-to-state replay parity."""
        with self._lock:
            if self._wal_indeterminate or not self.cstar.validate_invariants():
                return False

            prev = GENESIS_HASH
            replayed_cstar = CStarTwoPhaseSemilattice()
            replayed_digests: Dict[str, str] = {}
            replayed_tiers: Dict[str, str] = {}
            replayed_unlocks: Dict[str, int] = {}
            replayed_pinned: Dict[str, int] = {}
            replayed_consolidated: Set[str] = set()
            replayed_quarantined: Set[str] = set()
            replayed_used_tokens: Set[str] = set()
            replayed_sleep_cycle: int = 0
            replayed_quarantines: int = 0
            replayed_rejections: int = 0

            for idx, ev in enumerate(self.events):
                if ev.seq != idx or not _safe_compare_hex(prev, ev.prev_hash, expected_len=64):
                    return False
                try:
                    expected = LedgerEvent.compute_hash(
                        seq=ev.seq,
                        event_type=ev.event_type,
                        skill_id=ev.skill_id,
                        role_key=ev.role_key,
                        payload_sha256=ev.payload_sha256,
                        prev_hash=ev.prev_hash,
                        metadata=ev.metadata,
                    )
                except (TypeError, ValueError):
                    return False
                if not _safe_compare_hex(expected, ev.entry_hash, expected_len=64):
                    return False
                if not self.root_credential.verify_event_mac(ev.entry_hash, ev.event_mac):
                    return False

                meta = ev.metadata or {}
                if ev.event_type == "ENROLL":
                    try:
                        admitted, _ = replayed_cstar.enroll(ev.skill_id, role_key=ev.role_key)
                        if not admitted:
                            return False
                        tier_enum = RevocabilityTier(meta.get("tier", RevocabilityTier.TIME_LOCKED.value))
                        unl = _require_strict_int(meta.get("unlock_cycle", 0), "unlock_cycle", min_value=0)
                        pin = _require_strict_int(meta.get("pinned_epoch_id", 0), "pinned_epoch_id", min_value=0)
                    except (TypeError, ValueError):
                        return False
                    replayed_digests[ev.skill_id] = str(ev.payload_sha256)
                    replayed_tiers[ev.skill_id] = tier_enum.value
                    replayed_unlocks[ev.skill_id] = unl
                    replayed_pinned[ev.skill_id] = pin
                elif ev.event_type == "ROLE_REFUSE":
                    try:
                        admitted, _ = replayed_cstar.enroll(ev.skill_id, role_key=ev.role_key)
                    except (TypeError, ValueError):
                        return False
                    if admitted:
                        return False
                    replayed_rejections += 1
                elif ev.event_type == "EXCISE":
                    if ev.skill_id in replayed_consolidated or ev.skill_id in replayed_cstar.graduated_skills:
                        return False
                    try:
                        replayed_cstar.excise(ev.skill_id)
                    except (TypeError, ValueError):
                        return False
                    replayed_digests.pop(ev.skill_id, None)
                    replayed_tiers.pop(ev.skill_id, None)
                    replayed_unlocks.pop(ev.skill_id, None)
                    replayed_pinned.pop(ev.skill_id, None)
                elif ev.event_type == "CONSOLIDATE":
                    raw_mids = meta.get("mature_ids")
                    if not isinstance(raw_mids, (list, tuple)) or not raw_mids:
                        return False
                    try:
                        mature_ids = self._validate_skill_ids_batch(raw_mids, "mature_ids")
                    except (TypeError, ValueError):
                        return False
                    if not mature_ids:
                        return False
                    grad = bool(meta.get("graduated_from_revocable", False))
                    crypto_ok, tok_dig = self._verify_consolidate_event_crypto(
                        ev=ev,
                        prev_hash=prev,
                        sleep_cycle_before=replayed_sleep_cycle,
                        mature_ids=mature_ids,
                        grad=grad,
                    )
                    if not crypto_ok or not tok_dig or tok_dig in replayed_used_tokens:
                        return False
                    for sid in mature_ids:
                        if sid in replayed_quarantined:
                            return False
                        if sid in replayed_consolidated or sid in replayed_cstar.graduated_skills:
                            return False
                        if not replayed_cstar.is_live(sid):
                            return False
                        if sid not in replayed_tiers or sid not in replayed_unlocks:
                            return False
                        tier_val = replayed_tiers[sid]
                        unlock_cyc = replayed_unlocks[sid]
                        ok, _ = can_graduate_to_class_w(
                            current_cycle=replayed_sleep_cycle,
                            tier=tier_val,
                            unlock_cycle=unlock_cyc,
                            consent_valid=True,
                        )
                        if not ok:
                            return False
                    replayed_used_tokens.add(tok_dig)
                    replayed_consolidated.update(mature_ids)
                    replayed_sleep_cycle += 1
                    try:
                        sc_meta = _require_strict_int(meta.get("sleep_cycle", replayed_sleep_cycle), "sleep_cycle")
                    except ValueError:
                        return False
                    if sc_meta != replayed_sleep_cycle:
                        return False
                    if grad:
                        for sid in mature_ids:
                            replayed_cstar.graduate_to_class_w(sid)
                            replayed_digests.pop(sid, None)
                            replayed_tiers.pop(sid, None)
                            replayed_unlocks.pop(sid, None)
                            replayed_pinned.pop(sid, None)
                elif ev.event_type == "SLEEP_QUARANTINE":
                    replayed_quarantines += 1
                    raw_qids = meta.get("skill_ids")
                    if raw_qids is not None:
                        if not isinstance(raw_qids, (list, tuple)):
                            return False
                        try:
                            qids = self._validate_skill_ids_batch(raw_qids, "skill_ids")
                        except (TypeError, ValueError):
                            return False
                        replayed_quarantined.update(qids)
                    elif ev.skill_id:
                        replayed_quarantined.update(s for s in ev.skill_id.split(",") if s)
                    if "consent_token_digest" in meta:
                        q_tok = meta.get("consent_token_digest")
                        if not _is_valid_hex_str(q_tok, expected_len=64) or q_tok in replayed_used_tokens:
                            return False
                        replayed_used_tokens.add(str(q_tok))
                else:
                    return False

                prev = ev.entry_hash

            if replayed_cstar.to_dict() != self.cstar.to_dict():
                return False
            if replayed_digests != self.live_payload_digests:
                return False
            if replayed_tiers != self.skill_tiers:
                return False
            if replayed_unlocks != self.skill_unlock_cycles:
                return False
            if replayed_pinned != self.skill_pinned_epochs:
                return False
            if replayed_consolidated != self.consolidated_skills:
                return False
            if replayed_quarantined != self.quarantined_skills:
                return False
            if replayed_used_tokens != self.used_consent_tokens:
                return False
            if replayed_sleep_cycle != self.sleep_cycle:
                return False
            if replayed_quarantines != self.sleep_quarantine_count:
                return False
            if replayed_rejections != self.rejection_tick_count:
                return False
            return True

    def _unsigned_state_dict(self, *, tx_counter_override: Optional[int] = None) -> Dict[str, Any]:
        tx_val = int(self._tx_counter) if tx_counter_override is None else int(tx_counter_override)
        return {
            "schema_domain": "ledger_snapshot",
            "root_id": self.root_credential.root_id,
            "root_fingerprint": self.root_credential.public_key_fingerprint(),
            "cstar": self.cstar.to_dict(),
            "events": [ev.to_dict() for ev in self.events],
            "live_payload_digests": {k: self.live_payload_digests[k] for k in sorted(self.live_payload_digests)},
            "skill_tiers": {k: self.skill_tiers[k] for k in sorted(self.skill_tiers)},
            "skill_unlock_cycles": {k: self.skill_unlock_cycles[k] for k in sorted(self.skill_unlock_cycles)},
            "skill_pinned_epochs": {k: self.skill_pinned_epochs[k] for k in sorted(self.skill_pinned_epochs)},
            "consolidated_skills": sorted(self.consolidated_skills),
            "quarantined_skills": sorted(self.quarantined_skills),
            "used_consent_tokens": sorted(self.used_consent_tokens),
            "sleep_cycle": int(self.sleep_cycle),
            "sleep_quarantine_count": int(self.sleep_quarantine_count),
            "rejection_tick_count": int(self.rejection_tick_count),
            "tx_counter": tx_val,
        }

    def typed_audit_digest(self) -> str:
        """Collision-free `M3` type-tagged TLV digest over full `D_audit` state (invariant across WAL reload)."""
        with self._lock:
            self._check_not_indeterminate_locked()
            return sha256_typed_tlv(self._unsigned_state_dict())

    def serialize_state(self, *, tx_counter_override: Optional[int] = None, include_wal_store_key: bool = True) -> bytes:
        with self._lock:
            self._check_not_indeterminate_locked()
            unsigned_dict = self._unsigned_state_dict(tx_counter_override=tx_counter_override)
            if include_wal_store_key and self.wal is not None:
                unsigned_dict = dict(unsigned_dict)
                unsigned_dict["wal_store_key"] = self.wal._store_key
            unsigned_bytes = canonical_json_bytes(unsigned_dict)
            payload = dict(unsigned_dict)
            payload["state_mac"] = self.root_credential.sign_domain_state("ledger_snapshot", unsigned_bytes)
            return canonical_json_bytes(payload)

    def _persist_locked(
        self,
        wal_dir: Optional[Path | str] = None,
        *,
        _pre_serialized: Optional[bytes] = None,
    ) -> str:
        is_external = (
            wal_dir is not None
            and self.wal is not None
            and _canonical_dir_key(Path(wal_dir)) != _canonical_dir_key(self.wal.work_dir)
        )
        if wal_dir is None or (self.wal is not None and not is_external):
            store = self.wal
        else:
            store = AtomicWALStore(
                wal_dir,
                root_credential=self.root_credential,
                schema_domain="ledger",
                external_anchor=(None if is_external else self._external_anchor),
                fail_closed_on_missing_anchor=(False if is_external else self._fail_closed_on_missing_anchor),
            )
        if store is None:
            raise ValueError("No wal_dir configured on TwoWorldLedger.")

        chain_tip = self.events[-1].entry_hash if self.events else GENESIS_HASH
        if is_external:
            # Side-effect-free external export: never mutate primary WAL stream epoch or checkpoint counters!
            export_epoch = max(1, int(self._tx_counter))
            export_state = self.serialize_state(tx_counter_override=export_epoch, include_wal_store_key=False)
            if len(export_state) > DEFAULT_MAX_JSON_BYTES:
                raise ValueError(
                    f"WAL_PAYLOAD_TOO_LARGE: serialized ledger export ({len(export_state)} B) exceeds "
                    f"DEFAULT_MAX_JSON_BYTES ({DEFAULT_MAX_JSON_BYTES} B)."
                )
            img = AtomicWALStore.encode_image(
                epoch=export_epoch,
                payload=export_state,
                root_credential=self.root_credential,
                schema_domain="ledger",
            )
            digest = store.commit_image(tx_id=export_epoch, image_bytes=img, tip_digest=chain_tip)
            store.truncate_deltas()
            return digest

        snap = self._snapshot_state()
        prev_tx = self._tx_counter
        next_tx = prev_tx + 1
        state_bytes = (
            _pre_serialized
            if _pre_serialized is not None
            else self.serialize_state(tx_counter_override=next_tx)
        )
        if len(state_bytes) > DEFAULT_MAX_JSON_BYTES:
            raise ValueError(
                f"WAL_PAYLOAD_TOO_LARGE: serialized ledger snapshot ({len(state_bytes)} B) exceeds "
                f"DEFAULT_MAX_JSON_BYTES ({DEFAULT_MAX_JSON_BYTES} B)."
            )
        img = AtomicWALStore.encode_image(
            epoch=next_tx,
            payload=state_bytes,
            root_credential=self.root_credential,
            schema_domain="ledger",
        )
        try:
            digest = store.commit_image(tx_id=next_tx, image_bytes=img, tip_digest=chain_tip)
        except Exception:
            self._reconcile_from_wal_after_write_error_locked(snap)
            raise
        # Commit succeeded durably: advance counters BEFORE idempotent delta cleanup (B01-01: filtered up_to_tx_id=next_tx)!
        self._tx_counter = next_tx
        self._snapshot_tx_epoch = next_tx
        self._events_since_checkpoint = 0
        try:
            store.truncate_deltas()
        except Exception:
            pass
        return digest

    def persist(self, wal_dir: Optional[Path | str] = None) -> str:
        with self._lock:
            self._check_not_indeterminate_locked()
            return self._persist_locked(wal_dir=wal_dir)

    def _apply_replayed_event(self, ev: LedgerEvent) -> None:
        """Deterministically apply one verified `LedgerEvent` delta onto live ledger state."""
        prev = self.events[-1].entry_hash if self.events else GENESIS_HASH
        if ev.seq != len(self.events) or not _safe_compare_hex(prev, ev.prev_hash, expected_len=64):
            raise ValueError(f"WAL_DELTA_REPLAY_ERROR: broken hash link at seq {ev.seq}.")
        meta = ev.metadata or {}
        if ev.event_type == "ENROLL":
            admitted, _ = self.cstar.enroll(ev.skill_id, role_key=ev.role_key)
            if not admitted:
                raise ValueError(f"WAL_DELTA_REPLAY_ERROR: ENROLL rejected for {ev.skill_id!r}.")
            tier_enum = RevocabilityTier(meta.get("tier", RevocabilityTier.TIME_LOCKED.value))
            self.live_payload_digests[ev.skill_id] = str(ev.payload_sha256)
            self.skill_tiers[ev.skill_id] = tier_enum.value
            self.skill_unlock_cycles[ev.skill_id] = _require_strict_int(
                meta.get("unlock_cycle", 0), "unlock_cycle", min_value=0
            )
            self.skill_pinned_epochs[ev.skill_id] = _require_strict_int(
                meta.get("pinned_epoch_id", 0), "pinned_epoch_id", min_value=0
            )
        elif ev.event_type == "ROLE_REFUSE":
            admitted, _ = self.cstar.enroll(ev.skill_id, role_key=ev.role_key)
            if admitted:
                raise ValueError(f"WAL_DELTA_REPLAY_ERROR: ROLE_REFUSE unexpectedly admitted {ev.skill_id!r}.")
            self.rejection_tick_count += 1
        elif ev.event_type == "EXCISE":
            if ev.skill_id in self.consolidated_skills or ev.skill_id in self.cstar.graduated_skills:
                raise ValueError(f"WAL_DELTA_REPLAY_ERROR: cannot excise graduated skill {ev.skill_id!r}.")
            self.cstar.excise(ev.skill_id)
            self.live_payload_digests.pop(ev.skill_id, None)
            self.skill_tiers.pop(ev.skill_id, None)
            self.skill_unlock_cycles.pop(ev.skill_id, None)
            self.skill_pinned_epochs.pop(ev.skill_id, None)
        elif ev.event_type == "CONSOLIDATE":
            raw_mids = meta.get("mature_ids")
            if not isinstance(raw_mids, (list, tuple)) or not raw_mids:
                raise ValueError("WAL_DELTA_REPLAY_ERROR: empty mature_ids in CONSOLIDATE.")
            mature_ids = self._validate_skill_ids_batch(raw_mids, "mature_ids")
            if not mature_ids:
                raise ValueError("WAL_DELTA_REPLAY_ERROR: empty mature_ids in CONSOLIDATE.")
            grad = bool(meta.get("graduated_from_revocable", False))
            crypto_ok, tok_dig = self._verify_consolidate_event_crypto(
                ev=ev,
                prev_hash=prev,
                sleep_cycle_before=self.sleep_cycle,
                mature_ids=mature_ids,
                grad=grad,
            )
            if not crypto_ok or not tok_dig:
                raise ValueError("WAL_DELTA_REPLAY_ERROR: invalid CONSOLIDATE consent digest/token.")
            if tok_dig in self.used_consent_tokens:
                raise ValueError("WAL_DELTA_REPLAY_ERROR: duplicate consent_token_digest.")
            for sid in mature_ids:
                if sid in self.quarantined_skills:
                    raise ValueError(f"WAL_DELTA_REPLAY_ERROR: quarantined skill {sid!r} cannot consolidate.")
                if sid in self.consolidated_skills or sid in self.cstar.graduated_skills:
                    raise ValueError(f"WAL_DELTA_REPLAY_ERROR: duplicate graduation for {sid!r}.")
                if not self.cstar.is_live(sid):
                    raise ValueError(f"WAL_DELTA_REPLAY_ERROR: non-live consolidation for {sid!r}.")
                if sid not in self.skill_tiers or sid not in self.skill_unlock_cycles:
                    raise ValueError(f"WAL_DELTA_REPLAY_ERROR: missing tier/unlock_cycle metadata for {sid!r}.")
                tier_val = self.skill_tiers[sid]
                unlock_cyc = self.skill_unlock_cycles[sid]
                ok, reason = can_graduate_to_class_w(
                    current_cycle=self.sleep_cycle,
                    tier=tier_val,
                    unlock_cycle=unlock_cyc,
                    consent_valid=True,
                )
                if not ok:
                    raise ValueError(f"WAL_DELTA_REPLAY_ERROR: {reason}")
            self.used_consent_tokens.add(tok_dig)
            self.consolidated_skills.update(mature_ids)
            self.sleep_cycle += 1
            if _require_strict_int(meta.get("sleep_cycle", self.sleep_cycle), "sleep_cycle") != self.sleep_cycle:
                raise ValueError("WAL_DELTA_REPLAY_ERROR: sleep_cycle mismatch in CONSOLIDATE.")
            if grad:
                for sid in mature_ids:
                    self.cstar.graduate_to_class_w(sid)
                    self.live_payload_digests.pop(sid, None)
                    self.skill_tiers.pop(sid, None)
                    self.skill_unlock_cycles.pop(sid, None)
                    self.skill_pinned_epochs.pop(sid, None)
        elif ev.event_type == "SLEEP_QUARANTINE":
            self.sleep_quarantine_count += 1
            raw_qids = meta.get("skill_ids")
            if raw_qids is not None:
                if not isinstance(raw_qids, (list, tuple)):
                    raise ValueError("WAL_DELTA_REPLAY_ERROR: SLEEP_QUARANTINE skill_ids must be a sequence.")
                self.quarantined_skills.update(self._validate_skill_ids_batch(raw_qids, "skill_ids"))
            elif ev.skill_id:
                self.quarantined_skills.update(s for s in ev.skill_id.split(",") if s)
            if "consent_token_digest" in meta:
                q_tok = meta.get("consent_token_digest")
                if not _is_valid_hex_str(q_tok, expected_len=64) or q_tok in self.used_consent_tokens:
                    raise ValueError("WAL_DELTA_REPLAY_ERROR: invalid or duplicate SLEEP_QUARANTINE token digest.")
                self.used_consent_tokens.add(str(q_tok))
        else:
            raise ValueError(f"WAL_DELTA_REPLAY_ERROR: unknown event_type {ev.event_type!r}.")
        self.events.append(ev)

    @staticmethod
    def _validate_snapshot_payload(
        epoch: int,
        payload_bytes: bytes,
        root_credential: RootCredential,
    ) -> Tuple[Dict[str, Any], str]:
        data = loads_strict_json(payload_bytes)
        if not isinstance(data, dict):
            raise ValueError("Persisted WAL snapshot payload must be a JSON object.")
        if data.get("schema_domain") != "ledger_snapshot":
            raise ValueError(
                f"WAL_SCHEMA_DOMAIN_MISMATCH: expected 'ledger_snapshot', got {data.get('schema_domain')!r}."
            )
        stored_root_id = data.get("root_id")
        stored_fp = data.get("root_fingerprint")
        if stored_root_id != root_credential.root_id or not _safe_compare_hex(
            root_credential.public_key_fingerprint(), stored_fp, expected_len=64
        ):
            raise ValueError(
                "ROOT_CREDENTIAL_MISMATCH: persisted WAL root_id/root_fingerprint does not match RootCredential."
            )
        state_mac = data.get("state_mac")
        unsigned_data = {k: v for k, v in data.items() if k != "state_mac"}
        unsigned_bytes = canonical_json_bytes(unsigned_data)
        if not root_credential.verify_domain_state("ledger_snapshot", unsigned_bytes, state_mac):
            raise ValueError("WAL_STATE_MAC_INVALID: persisted ledger state failed RootCredential HMAC verification.")
        tx_val = _require_strict_int(data.get("tx_counter", epoch), "tx_counter", min_value=0)
        if tx_val != int(epoch):
            raise ValueError(f"TX_EPOCH_DESYNC: snapshot tx_counter ({tx_val}) != WAL epoch ({epoch}).")
        events_raw = data.get("events")
        if not isinstance(events_raw, list):
            raise ValueError("Persisted WAL snapshot events must be a list.")
        chain_tip = (
            _guards_require_utf8_str(events_raw[-1].get("entry_hash", GENESIS_HASH), "entry_hash")
            if events_raw
            else GENESIS_HASH
        )
        return data, chain_tip

    @classmethod
    def _materialize_from_snapshot_dict(
        cls,
        *,
        data: Dict[str, Any],
        epoch: int,
        root_credential: RootCredential,
        wal_dir: Optional[Path | str],
        wal_checkpoint_interval: int,
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
    ) -> "TwoWorldLedger":
        ledger = cls(
            root_credential=root_credential,
            wal_dir=wal_dir,
            wal_checkpoint_interval=wal_checkpoint_interval,
            external_anchor=external_anchor,
            fail_closed_on_missing_anchor=fail_closed_on_missing_anchor,
        )
        ledger.cstar = CStarTwoPhaseSemilattice.from_dict(data["cstar"])
        ledger.events = [LedgerEvent.from_dict(e) for e in data["events"]]
        ledger.live_payload_digests = {
            _guards_require_utf8_str(k, "live_payload_digests.k", allow_empty=False): _guards_require_utf8_str(
                v, "live_payload_digests.v", allow_empty=False
            )
            for k, v in data["live_payload_digests"].items()
        }
        ledger.skill_tiers = {
            _guards_require_utf8_str(k, "skill_tiers.k", allow_empty=False): _guards_require_utf8_str(
                v, "skill_tiers.v", allow_empty=False
            )
            for k, v in (data.get("skill_tiers") or {}).items()
        }
        ledger.skill_unlock_cycles = {
            _guards_require_utf8_str(k, "skill_unlock_cycles.k", allow_empty=False): _require_strict_int(
                v, "skill_unlock_cycles.v", min_value=0
            )
            for k, v in (data.get("skill_unlock_cycles") or {}).items()
        }
        ledger.skill_pinned_epochs = {
            _guards_require_utf8_str(k, "skill_pinned_epochs.k", allow_empty=False): _require_strict_int(
                v, "skill_pinned_epochs.v", min_value=0
            )
            for k, v in (data.get("skill_pinned_epochs") or {}).items()
        }
        ledger.consolidated_skills = set(
            _guards_require_utf8_str(x, "consolidated_skills", allow_empty=False)
            for x in data.get("consolidated_skills", ())
        )
        if "quarantined_skills" in data:
            ledger.quarantined_skills = set(
                _guards_require_utf8_str(x, "quarantined_skills", allow_empty=False)
                for x in (data.get("quarantined_skills") or ())
            )
        else:
            q_rebuilt: Set[str] = set()
            for ev in ledger.events:
                if ev.event_type == "SLEEP_QUARANTINE":
                    qids = (ev.metadata or {}).get("skill_ids")
                    if isinstance(qids, (list, tuple)):
                        q_rebuilt.update(cls._validate_skill_ids_batch(qids, "skill_ids"))
                    elif ev.skill_id:
                        q_rebuilt.update(s for s in ev.skill_id.split(",") if s)
            ledger.quarantined_skills = q_rebuilt
        ledger.used_consent_tokens = set(
            _guards_require_utf8_str(x, "used_consent_tokens", allow_empty=False)
            for x in data.get("used_consent_tokens", ())
        )
        ledger.sleep_cycle = _require_strict_int(data.get("sleep_cycle", 0), "sleep_cycle", min_value=0)
        ledger.sleep_quarantine_count = _require_strict_int(
            data.get("sleep_quarantine_count", 0), "sleep_quarantine_count", min_value=0
        )
        ledger.rejection_tick_count = _require_strict_int(
            data.get("rejection_tick_count", 0), "rejection_tick_count", min_value=0
        )
        ledger._tx_counter = int(epoch)
        ledger._snapshot_tx_epoch = int(epoch)
        return ledger

    @classmethod
    def load(
        cls,
        wal_dir: Path | str,
        root_credential: Optional[RootCredential] = None,
        *,
        wal_checkpoint_interval: int = 64,
        external_anchor: Optional[ExternalAnchorBackend] = None,
        fail_closed_on_missing_anchor: Optional[bool] = None,
    ) -> "TwoWorldLedger":
        work_p = Path(wal_dir)
        eff_fail_closed = (
            (external_anchor is not None)
            if fail_closed_on_missing_anchor is None
            else bool(fail_closed_on_missing_anchor)
        )
        store = AtomicWALStore(
            wal_dir,
            root_credential=root_credential,
            schema_domain="ledger",
            external_anchor=external_anchor,
            fail_closed_on_missing_anchor=eff_fail_closed,
        )

        # Hold ONE exclusive store lock across the ENTIRE load/recover/delta-replay/HWM-seal/truncate transaction!
        with store._exclusive_store_lock():
            has_any_files = any(
                (work_p / fname).exists() for fname in ("state.bin", "wal.log", "epoch.hwm", "events.wal")
            )
            if has_any_files and root_credential is None:
                raise ValueError(
                    "TwoWorldLedger.load requires the matching RootCredential to authenticate persisted WAL state."
                )

            def _pre_apply_with_anchor(
                ep: int,
                pay: bytes,
                prev_hwm_anchor: Optional[Tuple[int, int, str]],
            ) -> str:
                if root_credential is None:
                    raise ValueError("RootCredential required for TwoWorldLedger recovery.")
                cand_data, cand_tip = cls._validate_snapshot_payload(ep, pay, root_credential)
                cand_ledger = cls._materialize_from_snapshot_dict(
                    data=cand_data,
                    epoch=ep,
                    root_credential=root_credential,
                    wal_dir=None,
                    wal_checkpoint_interval=wal_checkpoint_interval,
                )
                if not cand_ledger.verify_chain():
                    raise ValueError("PRE_APPLY_CHAIN_INVALID: candidate snapshot failed verify_chain().")
                if prev_hwm_anchor is not None:
                    _h_snap, h_comm, h_tip = prev_hwm_anchor
                    if ep == h_comm and h_tip:
                        if not _safe_compare_hex(cand_tip, h_tip, expected_len=64):
                            raise ValueError(
                                "ANTI_ROLLBACK_TIP_MISMATCH: candidate snapshot tip conflicts with HWM anchor."
                            )
                    elif ep > h_comm and h_tip:
                        anc_ok = _safe_compare_hex(GENESIS_HASH, h_tip, expected_len=64) or any(
                            _safe_compare_hex(ev.entry_hash, h_tip, expected_len=64) for ev in cand_ledger.events
                        )
                        if not anc_ok:
                            raise ValueError(
                                "ANTI_ROLLBACK_LINEAGE_MISMATCH: candidate snapshot does not extend HWM ancestor tip."
                            )
                return cand_tip

            img = store._recover_locked(
                pre_apply_anchor_validator=_pre_apply_with_anchor if root_credential is not None else None
            )
            if img is None:
                if (
                    store._last_recovery_corrupt
                    or store.hwm_path.exists()
                    or store.delta_path.exists()
                    or store.state_path.exists()
                    or (store._last_hwm_anchor is not None)
                ):
                    raise ValueError(
                        "CORRUPTED_LEDGER_STATE: state.bin is missing, stale, or failed integrity "
                        "verification below authenticated epoch.hwm; refusing to reset TwoWorldLedger and wipe tombstones."
                    )
                return cls(
                    root_credential=root_credential,
                    wal_dir=wal_dir,
                    wal_checkpoint_interval=wal_checkpoint_interval,
                    external_anchor=external_anchor,
                    fail_closed_on_missing_anchor=fail_closed_on_missing_anchor,
                )
            if root_credential is None:
                raise ValueError(
                    "TwoWorldLedger.load requires the matching RootCredential to authenticate persisted WAL state."
                )
            decoded = store._decode_image_for_store(img)
            if decoded is None:
                raise ValueError("Corrupted WAL snapshot image detected during recovery.")
            epoch, payload_bytes = decoded
            data, _snap_tip = cls._validate_snapshot_payload(epoch, payload_bytes, root_credential)

            ledger = cls._materialize_from_snapshot_dict(
                data=data,
                epoch=epoch,
                root_credential=root_credential,
                wal_dir=wal_dir,
                wal_checkpoint_interval=wal_checkpoint_interval,
                external_anchor=external_anchor,
                fail_closed_on_missing_anchor=fail_closed_on_missing_anchor,
            )

            snapshot_events_len = len(ledger.events)
            prev_delta_seq: Optional[int] = None
            prev_delta_tx = int(ledger._tx_counter)

            raw_deltas: Optional[bytes] = None
            valid_delta_end: int = 0
            applied_new_deltas: int = 0
            ext_anchor_bound: Optional[Tuple[int, int, str]] = (
                store.external_anchor.read_anchor(store._store_key) if store.external_anchor is not None else None
            )
            if store.delta_path.exists():
                raw_deltas = store._read_bytes_safe(store.delta_path)
                delta_frames, valid_delta_end = AtomicWALStore.iter_valid_delta_frames_with_end(raw_deltas)
                cur_frame_offset = 0
                hdr_plus_sha = len(DELTA_MAGIC) + 20 + 32
                for f_seq, f_tx_id, dbytes in delta_frames:
                    # Wall-F3: never replay uncommitted delta frames strictly ahead of the authoritative external anchor (`W01-A02-F03`)!
                    if ext_anchor_bound is not None and int(f_tx_id) > ext_anchor_bound[1]:
                        valid_delta_end = cur_frame_offset
                        break
                    cur_frame_offset += hdr_plus_sha + len(dbytes)
                    if prev_delta_seq is not None and f_seq <= prev_delta_seq:
                        raise ValueError(
                            f"WAL_DELTA_DUPLICATE_OR_REGRESSED_SEQ: delta seq {f_seq} <= previous {prev_delta_seq}."
                        )
                    prev_delta_seq = f_seq
                    dobj = loads_strict_json(dbytes)
                    if not isinstance(dobj, dict) or not isinstance(dobj.get("event"), dict):
                        raise ValueError("WAL_DELTA_CORRUPTED: delta payload must be a JSON object with event.")
                    if set(dobj.keys()) != {"schema_domain", "tx_id", "event", "delta_mac"}:
                        raise ValueError("WAL_DELTA_CORRUPTED: unexpected or missing keys in delta JSON object.")
                    if dbytes != canonical_json_bytes(dobj):
                        raise ValueError("WAL_DELTA_NONCANONICAL: delta bytes do not match canonical JSON.")
                    if dobj.get("schema_domain") != "ledger_delta":
                        raise ValueError("WAL_DELTA_SCHEMA_MISMATCH: delta payload schema_domain != 'ledger_delta'.")
                    if _require_strict_int(dobj.get("tx_id"), "delta.tx_id", min_value=1) != int(f_tx_id):
                        raise ValueError("WAL_DELTA_TX_MISMATCH: frame tx_id != payload tx_id.")
                    d_mac = dobj.get("delta_mac")
                    d_unsigned = {"schema_domain": "ledger_delta", "tx_id": int(f_tx_id), "event": dobj["event"]}
                    if not root_credential.verify_domain_state(
                        "ledger_delta", canonical_json_bytes(d_unsigned), d_mac
                    ):
                        raise ValueError(
                            "WAL_DELTA_MAC_INVALID: incremental WAL delta failed RootCredential HMAC verification."
                        )
                    ev = LedgerEvent.from_dict(dobj["event"])
                    if ev.seq != f_seq:
                        raise ValueError(f"WAL_DELTA_CORRUPTED: frame seq {f_seq} != event seq {ev.seq}.")
                    if ev.seq < snapshot_events_len:
                        if not _safe_compare_hex(ledger.events[ev.seq].entry_hash, ev.entry_hash, expected_len=64):
                            raise ValueError("WAL_DELTA_CONFLICT: delta frame conflicts with compacted snapshot.")
                        continue
                    if ev.seq != len(ledger.events):
                        raise ValueError(
                            f"WAL_DELTA_GAP: expected next event seq {len(ledger.events)}, got {ev.seq}."
                        )
                    if int(f_tx_id) <= prev_delta_tx:
                        raise ValueError(
                            f"WAL_DELTA_TX_REGRESSION: delta tx_id {f_tx_id} <= previous {prev_delta_tx}."
                        )
                    ledger._apply_replayed_event(ev)
                    ledger._tx_counter = int(f_tx_id)
                    prev_delta_tx = int(f_tx_id)
                    ledger._events_since_checkpoint += 1
                    applied_new_deltas += 1

            if not ledger.verify_chain():
                raise ValueError("Recovered ledger failed cryptographic hash-chain / event-replay verification.")

            recovered_tip = ledger.events[-1].entry_hash if ledger.events else GENESIS_HASH
            # Also enforce external anchor bound on authenticated origin wal_store_key to block directory-move rollback (`W1-11-S06-F04`)!
            if external_anchor is not None:
                origin_skey = data.get("wal_store_key")
                if isinstance(origin_skey, str) and origin_skey and origin_skey != store._store_key:
                    origin_ext = external_anchor.read_anchor(origin_skey)
                    if origin_ext is not None:
                        _o_snap, o_comm, o_tip = origin_ext
                        if ledger._tx_counter < o_comm:
                            raise ValueError(
                                f"ANTI_ROLLBACK_TIP_MISMATCH: moved snapshot (tx={ledger._tx_counter}) "
                                f"is behind external monotonic anchor (tx={o_comm}) for origin store."
                            )
                        if ledger._tx_counter == o_comm and o_tip and not _safe_compare_hex(recovered_tip, o_tip, expected_len=64):
                            raise ValueError(
                                "ANTI_ROLLBACK_TIP_MISMATCH: moved snapshot tip conflicts with external anchor for origin store."
                            )
            hwm_anchor = store._last_hwm_anchor
            if hwm_anchor is None:
                store._advance_hwm_anchor_locked(
                    ledger._snapshot_tx_epoch,
                    ledger._tx_counter,
                    recovered_tip,
                    allow_missing_ext_on_genesis=(external_anchor is None or not eff_fail_closed),
                    write_external_anchor=(external_anchor is None),
                )
            else:
                hwm_snap_ep, hwm_commit_ep, hwm_tip = hwm_anchor
                if ledger._tx_counter < hwm_commit_ep:
                    raise ValueError(
                        f"ANTI_ROLLBACK_TIP_MISMATCH: recovered ledger (tx={ledger._tx_counter}, "
                        f"tip={recovered_tip[:16]}...) < authenticated HWM commit anchor "
                        f"(tx={hwm_commit_ep}, tip={hwm_tip[:16]}...)."
                    )
                if ledger._tx_counter == hwm_commit_ep:
                    if hwm_tip and not _safe_compare_hex(recovered_tip, hwm_tip, expected_len=64):
                        raise ValueError(
                            f"ANTI_ROLLBACK_TIP_MISMATCH: recovered ledger tip {recovered_tip[:16]}... "
                            f"does not match authenticated HWM commit anchor tip {hwm_tip[:16]}... "
                            f"at epoch {hwm_commit_ep}."
                        )
                    # Unconditionally heal stale local epoch.hwm (e.g. crash between external anchor & local HWM, `W2-07-S04-F05`)
                    store._advance_hwm_anchor_locked(
                        max(hwm_snap_ep, ledger._snapshot_tx_epoch),
                        ledger._tx_counter,
                        recovered_tip,
                        write_external_anchor=(external_anchor is None),
                    )
                else:
                    ancestor_ok = (
                        (not hwm_tip)
                        or _safe_compare_hex(GENESIS_HASH, hwm_tip, expected_len=64)
                        or any(_safe_compare_hex(ev.entry_hash, hwm_tip, expected_len=64) for ev in ledger.events)
                    )
                    if not ancestor_ok:
                        raise ValueError(
                            f"ANTI_ROLLBACK_TIP_MISMATCH: recovered ledger (tx={ledger._tx_counter}) "
                            f"does not extend authenticated HWM ancestor tip {hwm_tip[:16]}...!"
                        )
                    store._advance_hwm_anchor_locked(
                        max(hwm_snap_ep, ledger._snapshot_tx_epoch),
                        ledger._tx_counter,
                        recovered_tip,
                        write_external_anchor=(external_anchor is None),
                    )

            if raw_deltas is not None and store.delta_path.exists():
                if applied_new_deltas == 0 and ledger._tx_counter == ledger._snapshot_tx_epoch:
                    store._unlink_safe(store.delta_path)
                    _fsync_dir_if_posix(store.work_dir)
                elif valid_delta_end < len(raw_deltas):
                    if valid_delta_end == 0:
                        store._unlink_safe(store.delta_path)
                        _fsync_dir_if_posix(store.work_dir)
                    else:
                        store._atomic_write_replace(
                            store.delta_path,
                            store.work_dir / "events.wal.tmp",
                            raw_deltas[:valid_delta_end],
                        )

            return ledger
