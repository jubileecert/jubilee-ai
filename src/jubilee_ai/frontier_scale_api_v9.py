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
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
import time
import unicodedata
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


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
    _require(int(cap) >= 0 and int(num_skills) >= 1, "Require cap >= 0 and num_skills >= 1")
    return int(cap) // int(num_skills)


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

    def __init__(self, *, per_tenant_capacity: int = 16, pacing_bucket_us: float = 250.0) -> None:
        _require(per_tenant_capacity >= 1 and pacing_bucket_us > 0.0, "Invalid LRU capacity or pacing bucket")
        self.per_tenant_capacity = int(per_tenant_capacity)
        self.pacing_bucket_us = float(pacing_bucket_us)
        self._caches: Dict[str, OrderedDict[str, bytes]] = {}
        self._evictions: Dict[str, int] = {}

    def put(self, tenant_id: str, key: str, value: bytes) -> None:
        tid = str(tenant_id)
        cache = self._caches.setdefault(tid, OrderedDict())
        if key in cache:
            cache.move_to_end(key)
            cache[key] = bytes(value)
            return
        if len(cache) >= self.per_tenant_capacity:
            cache.popitem(last=False)
            self._evictions[tid] = self._evictions.get(tid, 0) + 1
        cache[key] = bytes(value)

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
        tid = str(tenant_id)
        cache = self._caches.get(tid)
        val: Optional[bytes] = None
        if cache is not None and key in cache:
            cache.move_to_end(key)
            val = cache[key]
        if raw_latency_us is not None:
            if isinstance(raw_latency_us, bool) or not isinstance(raw_latency_us, (int, float)):
                raise ValueError("raw_latency_us must be a finite non-negative float")
            obs_us = float(raw_latency_us)
            if not math.isfinite(obs_us) or obs_us < 0.0:
                raise ValueError(f"raw_latency_us must be finite and >= 0, got {raw_latency_us!r}")
        else:
            obs_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        if strict_constant_bucket and obs_us > self.pacing_bucket_us:
            raise ValueError(
                f"Observed latency {obs_us:.3f} us exceeded constant pacing ceiling {self.pacing_bucket_us:.3f} us"
            )
        paced_us = math.ceil(max(obs_us, 1e-6) / self.pacing_bucket_us) * self.pacing_bucket_us
        if enforce_wall_clock:
            target_ns = t0_ns + int(round(paced_us * 1000.0))
            while time.perf_counter_ns() < target_ns:
                rem_s = (target_ns - time.perf_counter_ns()) / 1e9
                if rem_s > 0.0005:
                    time.sleep(rem_s * 0.5)
        return val, float(paced_us)

    def tenant_evictions(self, tenant_id: str) -> int:
        return int(self._evictions.get(str(tenant_id), 0))


# =============================================================================
# V9-M33: Two-Tier Layer-l* Scoped Prefix KV Cache & Sticky TOCTOU Guard
# =============================================================================


class TwoTierScopedPrefixKVCache:
    """Layer-`l*` content-addressed prefix KV cache with sticky cold-start TOCTOU guard (`V9-M33`)."""

    def __init__(self, *, cut_layer: int) -> None:
        _require(cut_layer >= 1, "cut_layer l* must be >= 1")
        self.cut_layer = int(cut_layer)
        self._tier0_base: Dict[str, np.ndarray] = {}
        self._tier1_scoped: Dict[Tuple[str, str, str], np.ndarray] = {}
        self._tier1_skill_sets: Dict[Tuple[str, str, str], FrozenSet[str]] = {}
        self._tombstoned_skills: Set[str] = set()

    @staticmethod
    def active_set_digest(active_skills: Iterable[str]) -> str:
        # Injective 8-byte length-framed encoding eliminates comma-delimiter collisions (R3B-F02)
        ordered = sorted(set(str(x) for x in active_skills))
        return _hash_length_framed_strings(b"jubilee:v9:kv_tier1:v2:", ordered)

    def excise_skill(self, skill_id: str) -> None:
        """Sticky tombstone + active Tier-1 purge prevents ghost KV resurrection (`V9-M33`, R3B-F02)."""
        sid = str(skill_id)
        self._tombstoned_skills.add(sid)
        stale_keys = [k for k, sset in self._tier1_skill_sets.items() if sid in sset]
        for k in stale_keys:
            self._tier1_scoped.pop(k, None)
            self._tier1_skill_sets.pop(k, None)

    def put_tier0_base(self, prefix_hash: str, kv_tensor: np.ndarray) -> None:
        """Store untouched frozen base layers `0..l*-1` (safely shareable across tenants)."""
        self._tier0_base[str(prefix_hash)] = np.asarray(kv_tensor, dtype=np.float64).copy()

    def get_tier0_base(self, prefix_hash: str) -> Optional[np.ndarray]:
        v = self._tier0_base.get(str(prefix_hash))
        return None if v is None else v.copy()

    def put_tier1_scoped(
        self,
        *,
        tenant_id: str,
        active_skills: Iterable[str],
        prefix_hash: str,
        kv_tensor: np.ndarray,
    ) -> bool:
        """Commit Tier-1 (`>= l*`) KV only if NO active skill was tombstoned during in-flight load."""
        skill_set = frozenset(str(s) for s in active_skills)
        if skill_set.intersection(self._tombstoned_skills):
            return False
        key = (str(tenant_id), self.active_set_digest(skill_set), str(prefix_hash))
        self._tier1_scoped[key] = np.asarray(kv_tensor, dtype=np.float64).copy()
        self._tier1_skill_sets[key] = skill_set
        return True

    def get_tier1_scoped(
        self,
        *,
        tenant_id: str,
        active_skills: Iterable[str],
        prefix_hash: str,
    ) -> Optional[np.ndarray]:
        skill_set = frozenset(str(s) for s in active_skills)
        if skill_set.intersection(self._tombstoned_skills):
            return None
        key = (str(tenant_id), self.active_set_digest(skill_set), str(prefix_hash))
        v = self._tier1_scoped.get(key)
        return None if v is None else v.copy()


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

    def __init__(self, *, max_lease_delta_s: float = 5.0) -> None:
        _require(max_lease_delta_s >= 0.0 and math.isfinite(max_lease_delta_s), "Invalid max_lease_delta_s")
        self.max_lease_delta_s = float(max_lease_delta_s)
        self._regions: Dict[str, Set[str]] = {}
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
        t = self._validate_now_s(now_s)
        rid = str(region_id)
        cur = self._regions.setdefault(rid, set())
        cur.update(str(tb) for tb in tombstones)
        self._region_last_sync[rid] = max(t, self._region_last_sync.get(rid, t))
        self._region_lease_expiry[rid] = t + self.max_lease_delta_s
        return frozenset(cur)

    def merge_regions(self, region_a: str, region_b: str, *, now_s: float) -> FrozenSet[str]:
        t = self._validate_now_s(now_s)
        ra, rb = str(region_a), str(region_b)
        merged = self._regions.get(ra, set()).union(self._regions.get(rb, set()))
        self._regions[ra] = set(merged)
        self._regions[rb] = set(merged)
        self._region_last_sync[ra] = max(t, self._region_last_sync.get(ra, t))
        self._region_last_sync[rb] = max(t, self._region_last_sync.get(rb, t))
        self._region_lease_expiry[ra] = t + self.max_lease_delta_s
        self._region_lease_expiry[rb] = t + self.max_lease_delta_s
        return frozenset(merged)

    def check_serve(self, region_id: str, skill_id: str, *, now_s: float) -> GeoLeaseDecision:
        """Fail closed on non-finite timestamp, backward clock skew, unsynced region, expired lease (`now_s >= expiry`), or tombstone (`V9-M34`, R3B-F05/R4B-F05/B07-H07)."""
        rid = str(region_id)
        tombs = self._regions.get(rid, set())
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

    logps = np.array([float(observed_logprobs[tid]) for tid in delta_bias], dtype=np.float64)
    deltas = np.array([float(delta_bias[tid]) for tid in delta_bias], dtype=np.float64)
    if np.any(np.isnan(logps)) or np.any(np.isposinf(logps)):
        raise ValueError("observed_logprobs must not contain NaN or +inf (R3B-F07)")
    if not np.all(np.isfinite(deltas)):
        raise ValueError("delta_bias must contain only finite values (R3B-F07)")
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

    def __init__(self, *, initial_epoch: int = 1, active_skills: Iterable[str] = ()) -> None:
        self._current_epoch = int(initial_epoch)
        self._active_skills: FrozenSet[str] = frozenset(str(s) for s in active_skills)
        self._leases: Dict[str, Tuple[int, str]] = {}

    def control_plane_digest(self) -> str:
        # Length-framed encoding prevents comma-delimiter collisions between skill IDs (R3B-F02)
        prefix = b"jubilee:v9:cp:v2:" + struct.pack(">q", self._current_epoch)
        return _hash_length_framed_strings(prefix, sorted(self._active_skills))

    def open_stream(self, stream_id: str) -> Tuple[int, str]:
        sid = str(stream_id)
        lease = (self._current_epoch, self.control_plane_digest())
        self._leases[sid] = lease
        return lease

    def advance_epoch(self, new_active_skills: Iterable[str]) -> int:
        self._current_epoch += 1
        self._active_skills = frozenset(str(s) for s in new_active_skills)
        return self._current_epoch

    def verify_chunk_epoch(self, stream_id: str, chunk_epoch: int, chunk_digest: str) -> bool:
        """Reject torn-epoch splicing mid-stream."""
        lease = self._leases.get(str(stream_id))
        if lease is None:
            return False
        return lease == (int(chunk_epoch), str(chunk_digest))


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

    def __init__(self) -> None:
        self._records: Dict[str, CanonicalIngestRecord] = {}
        self._revoked_ids: Set[str] = set()

    def learn(self, record_id: str, *, scope: str, canonical_fact: str) -> CanonicalIngestRecord:
        rid = str(record_id)
        sc = str(scope).strip()
        fact = " ".join(str(canonical_fact).split())
        _require(len(rid) >= 1 and len(sc) >= 1 and len(fact) >= 1, "record_id, scope, and canonical_fact required")
        digest = _hash_length_framed_strings(b"jubilee:v9:ingest:rec:v2:", (rid, sc, fact))
        rec = CanonicalIngestRecord(rid, sc, fact, digest)
        self._records[rid] = rec
        return rec

    def excise(self, record_id: str) -> None:
        rid = str(record_id)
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
    for val, name in ((tpr, "tpr"), (fpr, "fpr"), (prevalence, "prevalence")):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.floating, np.integer)):
            raise ValueError(f"{name} must be a finite real in [0, 1]")
        if not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite")
    _require(0.0 <= float(tpr) <= 1.0 and 0.0 <= float(fpr) <= 1.0 and 0.0 <= float(prevalence) <= 1.0, "Rates must lie in [0, 1]")
    tpr_q = Fraction(float(tpr))
    fpr_q = Fraction(float(fpr))
    pi_q = Fraction(float(prevalence))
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
        prec = eval_to_prod_bayes_precision(tpr=tpr, fpr=fpr, prevalence=prod_prevalence)
        tv = float(tv_shift)
        _require(0.0 <= tv <= 1.0 and 0.0 < nominal_alpha < 1.0, "Invalid tv_shift or nominal_alpha")
        cov_lb = max(0.0, 1.0 - float(nominal_alpha) - tv)
        ok = (prec >= float(min_prod_precision)) and (cov_lb >= float(min_shifted_coverage))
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
