"""Jubilee AI v9.0 — Domains F6 & F7 K=100K-1M Scale, Multi-Tenant Isolation & Closed-API Engines.

Pure-NumPy + stdlib runtime implementations certified by `lean/V9M31..V9M42.lean`:
  - `per_row_syml1_guard` & `exact_uniform_quota` (`V9-M31`): zero-collateral per-row fault
    containment and exact `Upper == Lower` permutation-invariant uniform skill quota `cap // K`
  - `PartitionedPacedLRUGate` (`V9-M32`): per-tenant partitioned LRU + constant/bucketed pacing
  - `TwoTierScopedPrefixKVCache` (`V9-M33`): layer-`l*` content-addressed tenant-isolated prefix KV
    with sticky in-flight cold-start TOCTOU guard
  - `GeoReplicatedTombstoneLease` (`V9-M34`): join-semilattice `C*` tombstone union & bounded
    `tc + delta` geo-lease erasure fence
  - `ThreeTierCapabilityLattice` & `greybox_exact_lemma_cpp_shift` (`V9-M37`): strict `T < L < W`
    lattice and exact zero-outside-CE shift over closed `logprobs + logit_bias` APIs
  - `SpanningAnchorDriftCUSUM` (`V9-M38`): spanning-anchor canary + anytime-valid CUSUM quarantine
  - `StreamingSSELookaheadGate` (`V9-M39`): exact minimax `B* = L - 1` folded SSE lookahead scanner
  - `StreamEpochLeaseFence` (`V9-M40`): mid-stream SSE single-epoch lease & control-plane digest
  - `StatelessAutoIngestLedger` (`V9-M41`): stateless `ai.learn()` quotient (`Hot == Cold`, `k!`)
  - `eval_to_prod_bayes_precision` & `EvalToProdAuditGate` (`V9-M42`): exact Bayes base-rate OOD
    inversion & TV-shift / exchangeable conformal audit gate

Zero `assert` statements (`python -O -B` safe). Zero top-level heavy imports.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
import time
import unicodedata
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._guards import require_finite_float, require_strict_int, require_utf8_str


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_bool_tree(obj: Any, name: str) -> None:
    """Reject Python bool / np.bool_ / 0-D bool ndarray / object-array bools anywhere in `obj`."""
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError(f"{name} must be integer, not boolean")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must be integer, not boolean")
        if obj.dtype == object:
            for item in obj.flat:
                _reject_bool_tree(item, name)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_bool_tree(item, name)


def _hash_length_framed_strings(prefix: bytes, items: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(prefix)
    h.update(struct.pack(">Q", len(items)))
    for s in items:
        b = s.encode("utf-8")
        h.update(struct.pack(">Q", len(b)))
        h.update(b)
    return h.hexdigest()


# =============================================================================
# V9-M31: Per-Row symL1 Containment & Exact Uniform Quota (cap // K)
# =============================================================================


def exact_uniform_quota(cap: int, num_skills: int) -> int:
    """Exact `Upper == Lower` permutation-invariant uniform per-skill quota (`V9-M31`)."""
    c = require_strict_int(cap, "cap", min_value=0)
    k = require_strict_int(num_skills, "num_skills", min_value=1)
    return c // k


def per_row_syml1_guard(
    row_terms_int64: np.ndarray,
    *,
    cap: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Check per-row symmetric L1 exact-Z budget without collateral batch DoS (`V9-M31`, R3A-14/R3B-F04).

    Args:
        row_terms_int64: integer array of shape `(B, K)` or `(B, K, D)` containing per-skill terms.
        cap: non-negative symmetric integer budget (`<= 2^63 - 1`).

    Returns:
        `(valid_row_mask, row_sums_int64)` where overflowing rows are flagged individually while
        honest rows retain exact valid sums (never wrapping uint64 or truncating floats/bools).
    """
    if isinstance(cap, (bool, np.bool_)) or not isinstance(cap, (int, np.integer)):
        raise ValueError(f"cap must be an integer, not {type(cap).__name__}")
    c = int(cap)
    _require(0 <= c <= (1 << 63) - 1, "cap must lie in [0, 2^63 - 1]")

    if isinstance(row_terms_int64, np.ma.MaskedArray):
        raise ValueError("row_terms_int64 forbids MaskedArray inputs")
    if isinstance(row_terms_int64, (str, bytes, bytearray, memoryview)):
        raise ValueError("row_terms_int64 must be an integer array, not bytes/str")
    _reject_bool_tree(row_terms_int64, "row_terms_int64")
    raw = np.asarray(row_terms_int64)
    _require(raw.ndim in (2, 3) and raw.shape[0] >= 1, "row_terms_int64 must be 2D or 3D")
    if raw.dtype == object:
        for item in raw.flat:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"row_terms_int64 must contain only integers, got {type(item).__name__}")
    elif not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"row_terms_int64 must have integer dtype, got {raw.dtype}")

    b = raw.shape[0]
    valid = np.ones(b, dtype=bool)
    out_shape = (b,) if raw.ndim == 2 else (b, raw.shape[2])
    sums = np.zeros(out_shape, dtype=np.int64)

    for i in range(b):
        # Accumulate original values as arbitrary-precision Python ints BEFORE narrowing (zero uint64 wrap!)
        row_slice = raw[i]
        if raw.ndim == 2:
            vals = [int(v) for v in row_slice.tolist()]
            l1 = sum(abs(v) for v in vals)
            if l1 > c:
                valid[i] = False
            else:
                sums[i] = int(sum(vals))
        else:
            row_ok = True
            for d_idx in range(raw.shape[2]):
                col = [int(v) for v in row_slice[:, d_idx].tolist()]
                l1 = sum(abs(v) for v in col)
                if l1 > c:
                    row_ok = False
                    break
                sums[i, d_idx] = int(sum(col))
            if not row_ok:
                valid[i] = False
                sums[i] = 0
    return valid, sums


# =============================================================================
# V9-M32: Partitioned Timing-Paced Per-Tenant LRU Gate
# =============================================================================


class PartitionedPacedLRUGate:
    """Per-tenant partitioned LRU cache + quantized pacing eliminating timing side-channels (`V9-M32`)."""

    def __init__(
        self,
        *,
        per_tenant_capacity: int = 16,
        pacing_bucket_us: float = 250.0,
        max_tenants: int = 1024,
        max_value_bytes: int = 16 * 1024 * 1024,
        max_total_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        self.per_tenant_capacity = require_strict_int(per_tenant_capacity, "per_tenant_capacity", min_value=1)
        self.pacing_bucket_us = require_finite_float(pacing_bucket_us, "pacing_bucket_us", min_value=0.0)
        import sys as _sys

        _require(
            self.pacing_bucket_us >= _sys.float_info.min,
            f"pacing_bucket_us must be normal positive float (>= {_sys.float_info.min:g})",
        )
        self.max_tenants = require_strict_int(max_tenants, "max_tenants", min_value=1)
        self.max_value_bytes = require_strict_int(max_value_bytes, "max_value_bytes", min_value=0)
        self.max_total_bytes = require_strict_int(max_total_bytes, "max_total_bytes", min_value=0)
        self._caches: OrderedDict[str, OrderedDict[str, bytes]] = OrderedDict()
        self._evictions: Dict[str, int] = {}
        self._tenant_bytes: Dict[str, int] = {}
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return int(self._total_bytes)

    @property
    def tenant_count(self) -> int:
        return len(self._caches)

    def put(self, tenant_id: str, key: str, value: bytes) -> None:
        tid = require_utf8_str(tenant_id, "tenant_id")
        k = require_utf8_str(key, "key")
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"value must be bytes-like (bytes, bytearray, memoryview), got {type(value).__name__}"
            )
        raw = bytes(value)
        raw_len = len(raw)
        if raw_len > self.max_value_bytes:
            raise ValueError(f"VALUE_TOO_LARGE: {raw_len} bytes exceeds max_value_bytes={self.max_value_bytes}")
        if raw_len > self.max_total_bytes:
            raise ValueError(f"MAX_TOTAL_BYTES_EXCEEDED: {raw_len} bytes exceeds max_total_bytes={self.max_total_bytes}")

        cache = self._caches.get(tid)
        if cache is None and len(self._caches) >= self.max_tenants:
            raise ValueError(f"MAX_TENANTS_EXCEEDED: tenant_count={len(self._caches)} >= max_tenants={self.max_tenants}")

        # Atomic feasibility check BEFORE mutating or evicting any live tenant entries (`W3-04-S06-F01`):
        # even evicting 100% of `tid`'s own partition cannot free bytes held by other tenants.
        other_bytes = self._total_bytes - self._tenant_bytes.get(tid, 0)
        if other_bytes + raw_len > self.max_total_bytes:
            raise ValueError(
                f"MAX_TOTAL_BYTES_EXCEEDED: total_bytes={other_bytes + raw_len} > max_total_bytes={self.max_total_bytes}"
            )

        if cache is None:
            cache = OrderedDict()
            self._caches[tid] = cache
            self._tenant_bytes[tid] = 0
        else:
            self._caches.move_to_end(tid)

        old_val = cache.get(k)
        old_len = len(old_val) if old_val is not None else 0
        # Enforce byte budget strictly inside tenant's own partition (never cross-evict another tenant!)
        needed_delta = raw_len - old_len
        if self._total_bytes + needed_delta > self.max_total_bytes:
            # First evict oldest OTHER keys belonging strictly to `tid`
            other_keys = [ok for ok in cache.keys() if ok != k]
            evict_idx = 0
            while self._total_bytes + needed_delta > self.max_total_bytes and evict_idx < len(other_keys):
                ek = other_keys[evict_idx]
                evict_idx += 1
                ev_bytes = cache.pop(ek)
                el = len(ev_bytes)
                self._total_bytes -= el
                self._tenant_bytes[tid] -= el
                self._evictions[tid] = self._evictions.get(tid, 0) + 1
            if self._total_bytes + needed_delta > self.max_total_bytes:
                if len(cache) == 0:
                    self._caches.pop(tid, None)
                    self._tenant_bytes.pop(tid, None)
                raise ValueError(
                    f"MAX_TOTAL_BYTES_EXCEEDED: total_bytes={self._total_bytes + needed_delta} > max_total_bytes={self.max_total_bytes}"
                )

        if k in cache:
            cache.move_to_end(k)
            cache[k] = raw
            self._total_bytes += raw_len - old_len
            self._tenant_bytes[tid] += raw_len - old_len
            return
        if len(cache) >= self.per_tenant_capacity:
            _ek, ev_bytes = cache.popitem(last=False)
            el = len(ev_bytes)
            self._total_bytes -= el
            self._tenant_bytes[tid] -= el
            self._evictions[tid] = self._evictions.get(tid, 0) + 1
        cache[k] = raw
        self._total_bytes += raw_len
        self._tenant_bytes[tid] += raw_len

    def get(
        self,
        tenant_id: str,
        key: str,
        *,
        raw_latency_us: Optional[float] = None,
        enforce_wall_clock: bool = False,
        strict_constant_bucket: bool = False,
    ) -> Tuple[Optional[bytes], float]:
        """Fetch key strictly inside ``tenant_id``'s isolated partition & pace observed latency.

        When ``enforce_wall_clock=True``, measures actual wall-clock time via ``time.perf_counter_ns()``
        and pads execution to the next ``pacing_bucket_us`` boundary. When ``raw_latency_us`` is
        supplied (analytical pacing model), validates finite non-negative input and fails closed if
        ``strict_constant_bucket=True`` and ``raw_latency_us > pacing_bucket_us`` (preventing
        multi-bucket hit/miss timing leaks).
        """
        t0_ns = time.perf_counter_ns()
        tid = require_utf8_str(tenant_id, "tenant_id")
        k = require_utf8_str(key, "key")
        if raw_latency_us is not None:
            obs_us = require_finite_float(raw_latency_us, "raw_latency_us", min_value=0.0)
        else:
            obs_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        cache = self._caches.get(tid)
        val: Optional[bytes] = None
        if cache is not None:
            self._caches.move_to_end(tid)
            if k in cache:
                cache.move_to_end(k)
                val = cache[k]
        if raw_latency_us is None:
            obs_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        if enforce_wall_clock and self.pacing_bucket_us < 1e-3:
            raise ValueError(
                f"enforce_wall_clock=True requires pacing_bucket_us >= 1e-3 us (>= 1 ns), got {self.pacing_bucket_us!r}"
            )
        if strict_constant_bucket and obs_us > self.pacing_bucket_us:
            raise ValueError(
                f"Observed latency {obs_us:.3f} us exceeded constant pacing ceiling {self.pacing_bucket_us:.3f} us"
            )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratio = obs_us / self.pacing_bucket_us
        if not math.isfinite(ratio):
            raise ValueError("Paced latency overflowed finite float64 bounds")
        # Exact rational bucket ceiling & causal lower bound `paced_us >= obs_us` (`W5-02-S07-F03`)
        from fractions import Fraction

        obs_q = Fraction(obs_us)
        buck_q = Fraction(self.pacing_bucket_us)
        q_ratio = obs_q / buck_q
        buckets = max(1, (q_ratio.numerator + q_ratio.denominator - 1) // q_ratio.denominator)
        try:
            paced_us = float(buckets * buck_q)
        except OverflowError as exc:
            raise ValueError("Paced latency overflowed finite float64 bounds") from exc
        if not math.isfinite(paced_us):
            raise ValueError("Paced latency overflowed finite float64 bounds")
        if Fraction(paced_us) < obs_q:
            paced_us = math.nextafter(paced_us, math.inf)
            if not math.isfinite(paced_us):
                raise ValueError("Paced latency overflowed finite float64 bounds")
        if enforce_wall_clock:
            paced_ns_f = paced_us * 1000.0
            if not math.isfinite(paced_ns_f):
                raise ValueError("Paced latency overflowed wall-clock nanosecond bounds")
            target_ns = t0_ns + max(1, int(round(paced_ns_f)))
            while time.perf_counter_ns() < target_ns:
                rem_s = (target_ns - time.perf_counter_ns()) / 1e9
                if rem_s > 0.0005:
                    time.sleep(rem_s * 0.5)
        return val, float(paced_us)

    def evict_tenant(self, tenant_id: str) -> bool:
        """Explicitly retire a tenant partition and reclaim its bytes & metadata."""
        tid = require_utf8_str(tenant_id, "tenant_id")
        cache = self._caches.pop(tid, None)
        t_bytes = self._tenant_bytes.pop(tid, 0)
        self._evictions.pop(tid, None)
        if cache is None:
            return False
        self._total_bytes = max(0, self._total_bytes - t_bytes)
        return True

    def tenant_evictions(self, tenant_id: str) -> int:
        tid = require_utf8_str(tenant_id, "tenant_id")
        return int(self._evictions.get(tid, 0))


# =============================================================================
# V9-M33: Two-Tier Layer-l* Scoped Prefix KV Cache & Sticky TOCTOU Guard
# =============================================================================


class TwoTierScopedPrefixKVCache:
    """Layer-`l*` content-addressed prefix KV cache with sticky cold-start TOCTOU guard (`V9-M33`)."""

    def __init__(
        self,
        *,
        cut_layer: int,
        max_tier0_entries: int = 1024,
        max_tier1_entries: int = 4096,
        max_total_bytes: int = 256 * 1024 * 1024,
        max_tombstones: int = 65536,
    ) -> None:
        self.cut_layer = require_strict_int(cut_layer, "cut_layer", min_value=1)
        self.max_tier0_entries = require_strict_int(max_tier0_entries, "max_tier0_entries", min_value=1)
        self.max_tier1_entries = require_strict_int(max_tier1_entries, "max_tier1_entries", min_value=1)
        self.max_total_bytes = require_strict_int(max_total_bytes, "max_total_bytes", min_value=1)
        self.max_tombstones = require_strict_int(max_tombstones, "max_tombstones", min_value=1)
        self._tier0_base: OrderedDict[str, np.ndarray] = OrderedDict()
        self._tier1_scoped: OrderedDict[Tuple[str, str, str], np.ndarray] = OrderedDict()
        self._tier1_skill_sets: Dict[Tuple[str, str, str], FrozenSet[str]] = {}
        self._skill_to_tier1_keys: Dict[str, Set[Tuple[str, str, str]]] = {}
        self._tombstoned_skills: Set[str] = set()
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return int(self._total_bytes)

    @staticmethod
    def _validate_kv_tensor(kv_tensor: Any) -> np.ndarray:
        if isinstance(kv_tensor, np.ma.MaskedArray):
            raise ValueError("kv_tensor forbids MaskedArray inputs")
        if isinstance(kv_tensor, (str, bytes, bytearray, memoryview, bool, np.bool_)):
            raise ValueError(f"kv_tensor must be a numeric array, got {type(kv_tensor).__name__}")
        _reject_bool_tree(kv_tensor, "kv_tensor")
        arr = np.asarray(kv_tensor)
        if arr.dtype == np.bool_ or arr.dtype.hasobject or arr.dtype.kind not in ("f", "i", "u"):
            raise ValueError(f"kv_tensor must have finite real/integer numeric dtype, got {arr.dtype}")
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            raise ValueError("kv_tensor must contain only finite values")
        return np.array(arr, copy=True, order="C")

    @staticmethod
    def active_set_digest(active_skills: Iterable[str]) -> str:
        if isinstance(active_skills, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"active_skills must be an iterable of skill IDs, not bare {type(active_skills).__name__}.")
        # Injective 8-byte length-framed encoding eliminates comma-delimiter collisions (R3B-F02)
        ordered = sorted(set(require_utf8_str(x, "active_skills[]") for x in active_skills))
        return _hash_length_framed_strings(b"jubilee:v9:kv_tier1:v2:", ordered)

    def _remove_tier1_key(self, key: Tuple[str, str, str]) -> bool:
        arr = self._tier1_scoped.pop(key, None)
        sset = self._tier1_skill_sets.pop(key, None)
        if sset is not None:
            for s in sset:
                bucket = self._skill_to_tier1_keys.get(s)
                if bucket is not None:
                    bucket.discard(key)
                    if not bucket:
                        self._skill_to_tier1_keys.pop(s, None)
        if arr is None:
            return False
        self._total_bytes = max(0, self._total_bytes - int(arr.nbytes))
        return True

    def _evict_for_bytes(self, needed_bytes: int, *, prefer_tier: int) -> None:
        if needed_bytes > self.max_total_bytes:
            raise ValueError(f"KV_TENSOR_TOO_LARGE: {needed_bytes} bytes > max_total_bytes={self.max_total_bytes}")
        while self._total_bytes + needed_bytes > self.max_total_bytes:
            if prefer_tier == 0 and self._tier0_base:
                _k0, arr0 = self._tier0_base.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - int(arr0.nbytes))
            elif prefer_tier == 1 and self._tier1_scoped:
                oldest_k1 = next(iter(self._tier1_scoped))
                self._remove_tier1_key(oldest_k1)
            elif self._tier1_scoped:
                oldest_k1 = next(iter(self._tier1_scoped))
                self._remove_tier1_key(oldest_k1)
            elif self._tier0_base:
                _k0, arr0 = self._tier0_base.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - int(arr0.nbytes))
            else:
                break

    def excise_skill(self, skill_id: str) -> None:
        """Sticky tombstone + O(deg(skill)) active Tier-1 purge prevents ghost KV resurrection (`V9-M33`, R3B-F02)."""
        sid = require_utf8_str(skill_id, "skill_id")
        if sid not in self._tombstoned_skills and len(self._tombstoned_skills) >= self.max_tombstones:
            raise ValueError(f"MAX_TOMBSTONES_EXCEEDED: {len(self._tombstoned_skills)} >= {self.max_tombstones}")
        self._tombstoned_skills.add(sid)
        stale_keys = list(self._skill_to_tier1_keys.pop(sid, ()))
        for k in stale_keys:
            self._remove_tier1_key(k)

    def put_tier0_base(self, prefix_hash: str, kv_tensor: np.ndarray) -> None:
        """Store untouched frozen base layers `0..l*-1` (safely shareable across tenants)."""
        ph = require_utf8_str(prefix_hash, "prefix_hash")
        arr = self._validate_kv_tensor(kv_tensor)
        if int(arr.nbytes) > self.max_total_bytes:
            raise ValueError(f"KV_TENSOR_TOO_LARGE: {arr.nbytes} bytes > max_total_bytes={self.max_total_bytes}")
        old = self._tier0_base.pop(ph, None)
        if old is not None:
            self._total_bytes = max(0, self._total_bytes - int(old.nbytes))
        while len(self._tier0_base) >= self.max_tier0_entries:
            _k0, ev0 = self._tier0_base.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - int(ev0.nbytes))
        self._evict_for_bytes(int(arr.nbytes), prefer_tier=0)
        self._tier0_base[ph] = arr
        self._total_bytes += int(arr.nbytes)

    def get_tier0_base(self, prefix_hash: str) -> Optional[np.ndarray]:
        ph = require_utf8_str(prefix_hash, "prefix_hash")
        v = self._tier0_base.get(ph)
        if v is None:
            return None
        self._tier0_base.move_to_end(ph)
        return v.copy()

    def put_tier1_scoped(
        self,
        *,
        tenant_id: str,
        active_skills: Iterable[str],
        prefix_hash: str,
        kv_tensor: np.ndarray,
    ) -> bool:
        """Commit Tier-1 (`>= l*`) KV only if NO active skill was tombstoned during in-flight load."""
        if isinstance(active_skills, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"active_skills must be an iterable of skill IDs, not bare {type(active_skills).__name__}.")
        tid = require_utf8_str(tenant_id, "tenant_id")
        ph = require_utf8_str(prefix_hash, "prefix_hash")
        skill_set = frozenset(require_utf8_str(s, "active_skills[]") for s in active_skills)
        if skill_set.intersection(self._tombstoned_skills):
            return False
        arr = self._validate_kv_tensor(kv_tensor)
        if int(arr.nbytes) > self.max_total_bytes:
            raise ValueError(f"KV_TENSOR_TOO_LARGE: {arr.nbytes} bytes > max_total_bytes={self.max_total_bytes}")
        key = (tid, self.active_set_digest(skill_set), ph)
        if key in self._tier1_scoped:
            self._remove_tier1_key(key)
        while len(self._tier1_scoped) >= self.max_tier1_entries:
            oldest_k1 = next(iter(self._tier1_scoped))
            self._remove_tier1_key(oldest_k1)
        self._evict_for_bytes(int(arr.nbytes), prefer_tier=1)
        self._tier1_scoped[key] = arr
        self._tier1_skill_sets[key] = skill_set
        for s in skill_set:
            self._skill_to_tier1_keys.setdefault(s, set()).add(key)
        self._total_bytes += int(arr.nbytes)
        return True

    def get_tier1_scoped(
        self,
        *,
        tenant_id: str,
        active_skills: Iterable[str],
        prefix_hash: str,
    ) -> Optional[np.ndarray]:
        if isinstance(active_skills, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"active_skills must be an iterable of skill IDs, not bare {type(active_skills).__name__}.")
        tid = require_utf8_str(tenant_id, "tenant_id")
        ph = require_utf8_str(prefix_hash, "prefix_hash")
        skill_set = frozenset(require_utf8_str(s, "active_skills[]") for s in active_skills)
        if skill_set.intersection(self._tombstoned_skills):
            return None
        key = (tid, self.active_set_digest(skill_set), ph)
        v = self._tier1_scoped.get(key)
        if v is None:
            return None
        self._tier1_scoped.move_to_end(key)
        return v.copy()

    def evict_tier0(self, prefix_hash: str) -> bool:
        ph = require_utf8_str(prefix_hash, "prefix_hash")
        arr = self._tier0_base.pop(ph, None)
        if arr is None:
            return False
        self._total_bytes = max(0, self._total_bytes - int(arr.nbytes))
        return True

    def clear(self, *, clear_tombstones: bool = False) -> None:
        self._tier0_base.clear()
        self._tier1_scoped.clear()
        self._tier1_skill_sets.clear()
        self._skill_to_tier1_keys.clear()
        self._total_bytes = 0
        if clear_tombstones:
            self._tombstoned_skills.clear()


# =============================================================================
# V9-M34: Geo-Replicated Join-Semilattice Tombstone Union & Bounded Lease Fence
# =============================================================================


@dataclass(frozen=True)
class GeoLeaseDecision:
    allowed: bool
    reason: str
    effective_tombstone_count: int


class GeoReplicatedTombstoneLease:
    """Join-semilattice multi-region `C*` union & half-open `[tc, tc + delta)` erasure lease fence (`V9-M34`)."""

    def __init__(
        self,
        *,
        max_lease_delta_s: float = 5.0,
        max_regions: int = 256,
        max_tombstones: int = 65536,
    ) -> None:
        self.max_lease_delta_s = require_finite_float(max_lease_delta_s, "max_lease_delta_s", min_value=0.0)
        self.max_regions = require_strict_int(max_regions, "max_regions", min_value=1)
        self.max_tombstones = require_strict_int(max_tombstones, "max_tombstones", min_value=1)
        # Share immutable FrozenSet[str] across merged regions to avoid O(R * |T|) set duplication (`W2-10-S05-F15`)
        self._regions: Dict[str, FrozenSet[str]] = {}
        self._region_lease_expiry: Dict[str, float] = {}
        self._region_last_sync: Dict[str, float] = {}

    @staticmethod
    def _validate_now_s(now_s: float) -> float:
        if isinstance(now_s, (bool, np.bool_)) or not isinstance(now_s, (int, float, np.floating, np.integer)):
            raise ValueError(f"now_s must be a finite real number, got {now_s!r}")
        try:
            t = float(now_s)
        except OverflowError as exc:
            raise ValueError(f"now_s overflows float64: {now_s!r}") from exc
        if not math.isfinite(t):
            raise ValueError(f"now_s must be finite, got {now_s!r}")
        return t

    def sync_region(self, region_id: str, tombstones: Iterable[str], *, now_s: float) -> FrozenSet[str]:
        """Monotone join-semilattice sync (`A cup B`, immune to clock-skew LWW resurrection)."""
        if isinstance(tombstones, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"tombstones must be an iterable of skill IDs, not bare {type(tombstones).__name__}.")
        t = self._validate_now_s(now_s)
        rid = require_utf8_str(region_id, "region_id")
        if rid not in self._regions and len(self._regions) >= self.max_regions:
            raise ValueError(f"MAX_REGIONS_EXCEEDED: {len(self._regions)} >= {self.max_regions}")
        cur = self._regions.get(rid, frozenset())
        incoming = frozenset(require_utf8_str(tb, "tombstones[]") for tb in tombstones)
        merged = cur | incoming
        if len(merged) > self.max_tombstones:
            raise ValueError(f"MAX_TOMBSTONES_EXCEEDED: {len(merged)} > {self.max_tombstones}")
        self._regions[rid] = merged
        self._region_last_sync[rid] = max(t, self._region_last_sync.get(rid, t))
        self._region_lease_expiry[rid] = t + self.max_lease_delta_s
        return merged

    def merge_regions(self, region_a: str, region_b: str, *, now_s: float) -> FrozenSet[str]:
        t = self._validate_now_s(now_s)
        ra = require_utf8_str(region_a, "region_a")
        rb = require_utf8_str(region_b, "region_b")
        new_regions = (0 if ra in self._regions else 1) + (0 if (rb in self._regions or rb == ra) else 1)
        if len(self._regions) + new_regions > self.max_regions:
            raise ValueError(f"MAX_REGIONS_EXCEEDED: {len(self._regions) + new_regions} > {self.max_regions}")
        merged = self._regions.get(ra, frozenset()) | self._regions.get(rb, frozenset())
        if len(merged) > self.max_tombstones:
            raise ValueError(f"MAX_TOMBSTONES_EXCEEDED: {len(merged)} > {self.max_tombstones}")
        # Share the exact same immutable FrozenSet reference across both regions
        self._regions[ra] = merged
        self._regions[rb] = merged
        self._region_last_sync[ra] = max(t, self._region_last_sync.get(ra, t))
        self._region_last_sync[rb] = max(t, self._region_last_sync.get(rb, t))
        self._region_lease_expiry[ra] = t + self.max_lease_delta_s
        self._region_lease_expiry[rb] = t + self.max_lease_delta_s
        return merged

    def check_serve(self, region_id: str, skill_id: str, *, now_s: float) -> GeoLeaseDecision:
        """Fail closed on non-finite timestamp, backward clock skew, unsynced region, expired lease (`now_s >= expiry`), or tombstone (`V9-M34`, R3B-F05/R4B-F05/B07-H07)."""
        rid = str(region_id)
        tombs = self._regions.get(rid, frozenset())
        if isinstance(now_s, (bool, np.bool_)) or not isinstance(now_s, (int, float, np.floating, np.integer)):
            return GeoLeaseDecision(False, "INVALID_TIMESTAMP_FAIL_CLOSED", len(tombs))
        try:
            t = float(now_s)
        except OverflowError:
            return GeoLeaseDecision(False, "NONFINITE_TIMESTAMP_FAIL_CLOSED", len(tombs))
        if not math.isfinite(t):
            return GeoLeaseDecision(False, "NONFINITE_TIMESTAMP_FAIL_CLOSED", len(tombs))
        if rid not in self._region_lease_expiry:
            return GeoLeaseDecision(False, "REGION_UNSYNCED_FAIL_CLOSED", len(tombs))
        last_sync = self._region_last_sync.get(rid, -math.inf)
        if t < last_sync:
            return GeoLeaseDecision(False, "BACKWARD_CLOCK_SKEW_FAIL_CLOSED", len(tombs))
        expiry = self._region_lease_expiry[rid]
        if not math.isfinite(expiry) or t >= expiry:
            return GeoLeaseDecision(False, "GEO_LEASE_EXPIRED_FAIL_CLOSED", len(tombs))
        if str(skill_id) in tombs:
            return GeoLeaseDecision(False, "TOMBSTONED_IN_REGION", len(tombs))
        return GeoLeaseDecision(True, "LEASE_VALID", len(tombs))


# =============================================================================
# V9-M37: Three-Tier Capability Lattice & Exact Grey-Box Lemma C++ Shift
# =============================================================================


class ThreeTierCapabilityLattice:
    """Strict three-tier closed-API capability hierarchy: `TEXT_ONLY < LOGPROBS_LOGIT_BIAS < WEIGHT_ACCESS` (`V9-M37`)."""

    TEXT_ONLY = 0
    LOGPROBS_LOGIT_BIAS = 1
    WEIGHT_ACCESS = 2

    @classmethod
    def supports_exact_lemma_cpp(cls, tier: int, *, support_subset_of_observed: bool) -> bool:
        t = int(tier)
        if t >= cls.WEIGHT_ACCESS:
            return True
        if t == cls.LOGPROBS_LOGIT_BIAS:
            return bool(support_subset_of_observed)
        return False


def greybox_exact_lemma_cpp_shift(
    observed_logprobs: Dict[int, float],
    delta_bias: Dict[int, float],
) -> Tuple[Dict[int, float], float]:
    """Compute exact zero-outside-CE `Lemma C++` shift `c*` using ONLY observed top-k logprobs (`V9-M37`).

    Because the unknown full-vocabulary partition function `Z` cancels identically in
    `c* = log(sum_{i in S} p_i / sum_{i in S} p_i * exp(delta_i))`, this achieves EXACT
    `0.0` outside-support CE drift over closed `logprobs + logit_bias` APIs iff `S subseteq Obs`.
    """
    _require(len(delta_bias) >= 1, "delta_bias must specify at least one support token")
    missing = [tid for tid in delta_bias if tid not in observed_logprobs]
    _require(len(missing) == 0, f"Unobserved support tokens violate greybox observability law: {missing}")

    logp_list: List[float] = []
    delta_list: List[float] = []
    for tid in delta_bias:
        lp_raw = observed_logprobs[tid]
        if isinstance(lp_raw, (bool, np.bool_)) or not isinstance(lp_raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"observed_logprobs[{tid!r}] must be real numeric, got {type(lp_raw).__name__}")
        try:
            lp_f = float(lp_raw)
        except OverflowError as exc:
            raise ValueError(f"observed_logprobs[{tid!r}] overflowed float64") from exc
        if math.isnan(lp_f) or (math.isinf(lp_f) and lp_f > 0.0):
            raise ValueError("observed_logprobs must not contain NaN or +inf (R3B-F07)")
        logp_list.append(lp_f)
        delta_list.append(require_finite_float(delta_bias[tid], f"delta_bias[{tid!r}]"))
    logps = np.array(logp_list, dtype=np.float64)
    deltas = np.array(delta_list, dtype=np.float64)
    m1 = float(np.max(logps))
    if math.isinf(m1) and m1 < 0.0:
        # All support tokens have zero base probability; zero shift preserves outside distribution cleanly
        c_star = 0.0
        calibrated = {int(tid): float(delta_bias[tid]) for tid in delta_bias}
        return calibrated, c_star
    # Overflow-free shifted logsumexp: m1 cancels identically between numerator and denominator (R4B-F03)
    d_max = float(np.max(deltas))
    z_shift = logps - m1
    d_shift = deltas - d_max
    comb = z_shift + d_shift
    comb_max = float(np.max(comb))
    if not math.isfinite(comb_max):
        raise ValueError("greybox_exact_lemma_cpp_shift encountered non-finite shifted exponent")
    num_rel = math.log(float(np.sum(np.exp(z_shift))))
    den_rel = math.log(float(np.sum(np.exp(comb - comb_max)))) + comb_max
    c_star = float(num_rel - den_rel - d_max)
    if not math.isfinite(c_star):
        raise ValueError("greybox_exact_lemma_cpp_shift produced non-finite shift c*")
    calibrated = {int(tid): float(delta_bias[tid]) + c_star for tid in delta_bias}
    if not all(math.isfinite(v) for v in calibrated.values()):
        raise ValueError("greybox_exact_lemma_cpp_shift produced non-finite calibrated logit_bias (R4B-F03)")
    return calibrated, c_star


# =============================================================================
# V9-M38: Spanning-Anchor Canary & Anytime-Valid Drift CUSUM Quarantine
# =============================================================================


@dataclass(frozen=True)
class DriftCUSUMStatus:
    statistic: float
    quarantined: bool
    steps_observed: int
    last_residual: float


class SpanningAnchorDriftCUSUM:
    """Spanning-anchor canary + Page-CUSUM quarantine detector for silent upstream API drift (`V9-M38`)."""

    def __init__(
        self,
        reference_anchors: np.ndarray,
        *,
        drift_allowance: float = 0.02,
        quarantine_threshold: float = 0.5,
    ) -> None:
        ref = np.asarray(reference_anchors, dtype=np.float64)
        _require(ref.ndim == 2 and ref.shape[0] >= 1 and bool(np.all(np.isfinite(ref))), "reference_anchors must be finite (m, d)")
        _require(
            math.isfinite(drift_allowance) and drift_allowance >= 0.0 and math.isfinite(quarantine_threshold) and quarantine_threshold > 0.0,
            "Invalid CUSUM parameters",
        )
        self._ref = ref.copy()
        self.drift_allowance = float(drift_allowance)
        self.quarantine_threshold = float(quarantine_threshold)
        self._cusum = 0.0
        self._steps = 0
        self._quarantined = False

    def observe(self, current_anchors: np.ndarray) -> DriftCUSUMStatus:
        cur = np.asarray(current_anchors, dtype=np.float64)
        _require(cur.shape == self._ref.shape, "Canary anchor shape mismatch")
        self._steps += 1
        # Fail-closed on non-finite canary observation: quarantine immediately without clearing evidence (C01-16)
        if not bool(np.all(np.isfinite(cur))):
            self._quarantined = True
            return DriftCUSUMStatus(
                statistic=float(self._cusum),
                quarantined=True,
                steps_observed=self._steps,
                last_residual=float("nan"),
            )
        diffs = np.linalg.norm(cur - self._ref, axis=1)
        if not bool(np.all(np.isfinite(diffs))):
            self._quarantined = True
            return DriftCUSUMStatus(
                statistic=float(self._cusum),
                quarantined=True,
                steps_observed=self._steps,
                last_residual=float("inf"),
            )
        residual = float(np.max(diffs))
        self._cusum = max(0.0, self._cusum + (residual - self.drift_allowance))
        if self._cusum >= self.quarantine_threshold:
            self._quarantined = True
        return DriftCUSUMStatus(
            statistic=float(self._cusum),
            quarantined=bool(self._quarantined),
            steps_observed=self._steps,
            last_residual=residual,
        )


# =============================================================================
# V9-M39: Exact Minimax B* = L - 1 Folded Streaming SSE Lookahead Gate
# =============================================================================


class StreamingSSELookaheadGate:
    """Carry-over Unicode-folded streaming SSE scanner with exact minimax `B* = L - 1` buffer (`V9-M39`)."""

    _ZERO_WIDTH = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad", "\u2060"})

    def __init__(self, forbidden_patterns: Sequence[str]) -> None:
        folded = [self.fold(p) for p in forbidden_patterns]
        _require(len(folded) >= 1 and all(len(p) >= 1 for p in folded), "Require non-empty forbidden patterns")
        self._patterns: Tuple[str, ...] = tuple(sorted(set(folded)))
        self.max_pattern_len: int = max(len(p) for p in self._patterns)
        self.minimax_buffer_len: int = self.max_pattern_len - 1  # Exact B* = L - 1 on folded units!
        # Extend carry lookahead whenever any pattern decomposes under NFKD so cross-chunk combining marks cannot slip past (R3B-F06)
        max_nfkd_composed = max(
            (len(unicodedata.normalize("NFKD", p)) for p in self._patterns if unicodedata.normalize("NFKD", p) != p),
            default=0,
        )
        self._carry_len: int = max(self.minimax_buffer_len, max_nfkd_composed)
        self._buffer: str = ""
        self._halted: bool = False

    @classmethod
    def fold(cls, text: str) -> str:
        """Idempotent Unicode NFKC + casefold + zero-width stripping to fixpoint (R3B-F06)."""
        cur = str(text)
        for _ in range(4):
            stripped = "".join(ch for ch in cur if ch not in cls._ZERO_WIDTH)
            nxt = unicodedata.normalize("NFKC", stripped).casefold()
            nxt = "".join(ch for ch in nxt if ch not in cls._ZERO_WIDTH)
            if nxt == cur:
                return cur
            cur = nxt
        return cur

    @property
    def halted(self) -> bool:
        return self._halted

    @staticmethod
    def _is_starter(ch: str) -> bool:
        """True iff `ch` is a Unicode starter (ccc == 0) that cannot compose leftward (excludes Hangul V/T Jamo, R4B-F02)."""
        cp = ord(ch)
        if 0x1160 <= cp <= 0x11FF:
            return False
        return unicodedata.combining(ch) == 0

    def push_chunk(self, chunk: str) -> Tuple[str, bool]:
        """Ingest SSE delta chunk; returns `(safe_emitted_folded_text, violation_triggered)`.

        Re-folds across starter-aligned carry boundaries so cross-chunk combining marks (including
        arbitrary lower-CCC reordering past higher-CCC marks) cannot evade forbidden patterns (R3B-F06/R4B-F02).
        """
        if self._halted:
            return "", True
        combined = self.fold(self._buffer + str(chunk))
        for pat in self._patterns:
            if pat in combined:
                self._halted = True
                self._buffer = ""
                return "", True
        # UAX #15 Stream-Safe combining-run cap (30 consecutive non-starters): fail closed on adversarial mark flooding
        non_starter_run = 0
        starters: List[int] = []
        for idx, ch in enumerate(combined):
            if self._is_starter(ch):
                non_starter_run = 0
                starters.append(idx)
            else:
                non_starter_run += 1
                if non_starter_run > 30:
                    self._halted = True
                    self._buffer = ""
                    return "", True
        # Retain at least `self._carry_len` trailing STARTERS (plus all attached combining marks) in `_buffer` (R4B-F02)
        if self._carry_len == 0:
            if not starters:
                self._buffer = combined
                return "", False
            # Keep the final starter + its combining marks until next starter arrives so trailing marks can compose safely
            if len(starters) <= 1:
                self._buffer = combined
                return "", False
            emit_len = starters[-1]
        elif len(starters) <= self._carry_len:
            self._buffer = combined
            return "", False
        else:
            emit_len = starters[len(starters) - self._carry_len]
        emit = combined[:emit_len]
        self._buffer = combined[emit_len:]
        return emit, False

    def flush(self) -> str:
        if self._halted:
            return ""
        rem = self._buffer
        self._buffer = ""
        return rem


# =============================================================================
# V9-M40: Mid-Stream SSE Epoch Lease Linearizer & Control-Plane Digest
# =============================================================================


class StreamEpochLeaseFence:
    """Pins each streaming SSE response to a single epoch lease (`epoch_lease_linearizable`, `V9-M40`)."""

    def __init__(
        self,
        *,
        initial_epoch: int = 1,
        active_skills: Iterable[str] = (),
        max_active_streams: int = 4096,
    ) -> None:
        self._current_epoch = require_strict_int(initial_epoch, "initial_epoch", min_value=0)
        self.max_active_streams = require_strict_int(max_active_streams, "max_active_streams", min_value=1)
        if isinstance(active_skills, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"active_skills must be an iterable of skill IDs, not bare {type(active_skills).__name__}.")
        self._active_skills: FrozenSet[str] = frozenset(require_utf8_str(s, "active_skills[]") for s in active_skills)
        self._leases: Dict[str, Tuple[int, str]] = {}

    @property
    def active_stream_count(self) -> int:
        return len(self._leases)

    def control_plane_digest(self) -> str:
        # Binary length-framed arbitrary-precision epoch + skills digest (immune to 4,300-digit str() DoS)
        ep_len = max(1, (self._current_epoch.bit_length() + 7) // 8)
        ep_bytes = self._current_epoch.to_bytes(ep_len, "big")
        prefix = b"jubilee:v9:cp:v4:" + struct.pack(">Q", len(ep_bytes)) + ep_bytes
        return _hash_length_framed_strings(prefix, sorted(self._active_skills))

    def open_stream(self, stream_id: str) -> Tuple[int, str]:
        sid = require_utf8_str(stream_id, "stream_id")
        if sid in self._leases:
            raise ValueError(f"STREAM_ALREADY_OPEN: stream_id {sid!r} already holds an active lease")
        if len(self._leases) >= self.max_active_streams:
            raise ValueError(
                f"MAX_ACTIVE_STREAMS_EXCEEDED: active={len(self._leases)} >= max_active_streams={self.max_active_streams}"
            )
        lease = (self._current_epoch, self.control_plane_digest())
        self._leases[sid] = lease
        return lease

    def close_stream(self, stream_id: str) -> bool:
        """Explicitly release a stream's epoch lease (`W2-10-S05-F10`)."""
        sid = require_utf8_str(stream_id, "stream_id")
        return self._leases.pop(sid, None) is not None

    @contextlib.contextmanager
    def stream_lease(self, stream_id: str) -> Iterator[Tuple[int, str]]:
        """Context manager guaranteeing lease release on exit or exception."""
        lease = self.open_stream(stream_id)
        try:
            yield lease
        finally:
            self.close_stream(stream_id)

    def advance_epoch(self, new_active_skills: Iterable[str]) -> int:
        if isinstance(new_active_skills, (str, bytes, bytearray, memoryview)):
            raise TypeError(
                f"new_active_skills must be an iterable of skill IDs, not bare {type(new_active_skills).__name__}."
            )
        self._current_epoch += 1
        self._active_skills = frozenset(require_utf8_str(s, "new_active_skills[]") for s in new_active_skills)
        return self._current_epoch

    def verify_chunk_epoch(self, stream_id: str, chunk_epoch: int, chunk_digest: str) -> bool:
        """Reject torn-epoch splicing mid-stream."""
        if not isinstance(stream_id, str) or not isinstance(chunk_digest, str):
            return False
        if isinstance(chunk_epoch, (bool, np.bool_)) or not isinstance(chunk_epoch, (int, np.integer)):
            return False
        lease = self._leases.get(stream_id)
        if lease is None:
            return False
        return lease == (int(chunk_epoch), chunk_digest)


# =============================================================================
# V9-M41: Stateless Auto-Ingest Ledger (`ai.learn(raw_text)`)
# =============================================================================


@dataclass(frozen=True)
class CanonicalIngestRecord:
    record_id: str
    scope: str
    canonical_fact: str
    sha256_hex: str


class StatelessAutoIngestLedger:
    """Stateless `ai.learn(raw_text)` extraction ledger ensuring `Hot == Cold` and `k!` prompt order (`V9-M41`)."""

    def __init__(self, *, max_records: int = 65536, max_revoked_ids: int = 65536) -> None:
        self.max_records = require_strict_int(max_records, "max_records", min_value=1)
        self.max_revoked_ids = require_strict_int(max_revoked_ids, "max_revoked_ids", min_value=1)
        self._records: Dict[str, CanonicalIngestRecord] = {}
        self._revoked_ids: Set[str] = set()

    def learn(self, record_id: str, *, scope: str, canonical_fact: str) -> CanonicalIngestRecord:
        rid = require_utf8_str(record_id, "record_id")
        sc = require_utf8_str(scope, "scope").strip()
        fact = " ".join(require_utf8_str(canonical_fact, "canonical_fact").split())
        _require(len(rid) >= 1 and len(sc) >= 1 and len(fact) >= 1, "record_id, scope, and canonical_fact required")
        # Sticky C* fail-closed guard BEFORE allocating/writing `_records` (blocks zombie heap leak `W2-10-S05-F11`)
        if rid in self._revoked_ids:
            raise ValueError(f"RECORD_REVOKED: cannot re-ingest excised record_id {rid!r}")
        if rid not in self._records and len(self._records) >= self.max_records:
            raise ValueError(f"MAX_RECORDS_EXCEEDED: {len(self._records)} >= {self.max_records}")
        digest = _hash_length_framed_strings(b"jubilee:v9:ingest:rec:v2:", (rid, sc, fact))
        rec = CanonicalIngestRecord(rid, sc, fact, digest)
        self._records[rid] = rec
        return rec

    def excise(self, record_id: str) -> None:
        rid = require_utf8_str(record_id, "record_id")
        if rid not in self._revoked_ids and len(self._revoked_ids) >= self.max_revoked_ids:
            raise ValueError(f"MAX_REVOKED_IDS_EXCEEDED: {len(self._revoked_ids)} >= {self.max_revoked_ids}")
        self._revoked_ids.add(rid)
        self._records.pop(rid, None)

    def active_records_canonical(self) -> List[CanonicalIngestRecord]:
        """Deterministic `k!`-invariant sorted active record wire."""
        return sorted(
            (r for rid, r in self._records.items() if rid not in self._revoked_ids),
            key=lambda r: (r.scope, r.record_id, r.sha256_hex),
        )

    def canonical_prompt_wire(self) -> str:
        return "\n".join(f"[{r.scope}] {r.canonical_fact}" for r in self.active_records_canonical())

    def state_digest(self) -> str:
        # Length-framed digest over structured records prevents bracket/newline delimiter collisions (R3B-F02)
        h = hashlib.sha256()
        active = self.active_records_canonical()
        h.update(b"jubilee:v9:ingest:state:v2:")
        h.update(struct.pack(">Q", len(active)))
        for r in active:
            for field in (r.record_id, r.scope, r.canonical_fact):
                fb = field.encode("utf-8")
                h.update(struct.pack(">Q", len(fb)))
                h.update(fb)
        return h.hexdigest()


# =============================================================================
# V9-M42: Eval-to-Prod Bayes Base-Rate Precision Inversion & Audit Gate
# =============================================================================


def eval_to_prod_bayes_precision(*, tpr: float, fpr: float, prevalence: float) -> float:
    """Exact Bayes positive predictive value (`V9-M42` base-rate precision inversion, R3A-15).

    Computed in exact rational arithmetic so extreme tiny rates (e.g. `tpr = prevalence = 1e-200, fpr = 0`)
    never underflow to `0.0` instead of `1.0`.
    """
    tpr_f = require_finite_float(tpr, "tpr", min_value=0.0, max_value=1.0)
    fpr_f = require_finite_float(fpr, "fpr", min_value=0.0, max_value=1.0)
    pi_f = require_finite_float(prevalence, "prevalence", min_value=0.0, max_value=1.0)
    tpr_q = Fraction(tpr_f)
    fpr_q = Fraction(fpr_f)
    pi_q = Fraction(pi_f)
    num_q = tpr_q * pi_q
    den_q = num_q + fpr_q * (Fraction(1, 1) - pi_q)
    return 0.0 if den_q <= 0 else float(num_q / den_q)


@dataclass(frozen=True)
class EvalToProdAuditVerdict:
    passed: bool
    prod_precision: float
    tv_shift: float
    shifted_coverage_lower_bound: float


class EvalToProdAuditGate:
    """Certifies production OOD precision and TV-shifted conformal coverage (`V9-M42`)."""

    @staticmethod
    def audit(
        *,
        tpr: float,
        fpr: float,
        prod_prevalence: float,
        min_prod_precision: float = 0.80,
        nominal_alpha: float = 0.05,
        tv_shift: float = 0.02,
        min_shifted_coverage: float = 0.90,
    ) -> EvalToProdAuditVerdict:
        tpr_f = require_finite_float(tpr, "tpr", min_value=0.0, max_value=1.0)
        fpr_f = require_finite_float(fpr, "fpr", min_value=0.0, max_value=1.0)
        pi_f = require_finite_float(prod_prevalence, "prod_prevalence", min_value=0.0, max_value=1.0)
        min_prec_f = require_finite_float(min_prod_precision, "min_prod_precision", min_value=0.0, max_value=1.0)
        alpha_f = require_finite_float(nominal_alpha, "nominal_alpha", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True)
        tv = require_finite_float(tv_shift, "tv_shift", min_value=0.0, max_value=1.0)
        min_cov_f = require_finite_float(min_shifted_coverage, "min_shifted_coverage", min_value=0.0, max_value=1.0)

        tpr_q = Fraction(tpr_f)
        fpr_q = Fraction(fpr_f)
        pi_q = Fraction(pi_f)
        num_q = tpr_q * pi_q
        den_q = num_q + fpr_q * (Fraction(1, 1) - pi_q)
        prec_q = Fraction(0, 1) if den_q <= 0 else (num_q / den_q)
        prec = float(prec_q)

        # Exact rational shifted coverage avoids float64 cancellation false-PASS (`1.0 - 1e-17 - 1e-17 == 1.0`)
        cov_lb_q = max(Fraction(0, 1), Fraction(1, 1) - Fraction(alpha_f) - Fraction(tv))
        cov_lb = float(cov_lb_q)
        if cov_lb > 0.0 and Fraction(cov_lb) > cov_lb_q:
            cov_lb = math.nextafter(cov_lb, 0.0)
        ok = (prec_q >= Fraction(min_prec_f)) and (cov_lb_q >= Fraction(min_cov_f))
        return EvalToProdAuditVerdict(
            passed=bool(ok),
            prod_precision=float(prec),
            tv_shift=tv,
            shifted_coverage_lower_bound=float(cov_lb),
        )


__all__ = [
    "CanonicalIngestRecord",
    "DriftCUSUMStatus",
    "EvalToProdAuditGate",
    "EvalToProdAuditVerdict",
    "GeoLeaseDecision",
    "GeoReplicatedTombstoneLease",
    "PartitionedPacedLRUGate",
    "SpanningAnchorDriftCUSUM",
    "StatelessAutoIngestLedger",
    "StreamEpochLeaseFence",
    "StreamingSSELookaheadGate",
    "ThreeTierCapabilityLattice",
    "TwoTierScopedPrefixKVCache",
    "eval_to_prod_bayes_precision",
    "exact_uniform_quota",
    "greybox_exact_lemma_cpp_shift",
    "per_row_syml1_guard",
]
