# SPDX-License-Identifier: Apache-2.0
"""D02 GhostRank: Tenant-Scoped Lock-Free Prose OOD Calibration & Exact Unlearning.

Combines the exact two-view Q15 GhostRank decision kernel (`GhostKernel` / `Kernel`),
the leave-two-out ghost multiplicity bound (`ghost_count`, `cutoffs`), the tenant-scoped
`GhostRank` facade over `TwoWorldHybridMemory`, and the optional dynamic singleton
calibration oracle (`SingletonMax`, `GhostCalibration` / `Calibration`).

Hardening upgrades over the v10.2 draft:
  1. Lock-Free Reader Snapshot in `GhostRank.answer`:
     Locks (`m._lock`, `m.bm25._lock`, `m.dense._lock`, `m.cstar._lock`) are held ONLY
     during Phase 1 (sync + `_decide` + immutable snapshot of `(rev, decision, masked_texts,
     spans_copy)`) and Phase 3 (atomic revision check `m.cstar.revision == rev` +
     `m.cstar.is_live(winner_sid)` + authorized span extraction). ALL locks are released
     before invoking `reader(query, ...)` across the 6 permutations so concurrent writers
     and readers never stall on reader latency, while any concurrent mutation causes
     Phase 3 to fail closed (`return None`).
  2. Per-Tenant / Per-Cell Capacity Guard (`max_cell_size: int = 2048`):
     Enforces bounded cell cardinality so pairwise `O(N^2)` ghost-calibration stays within
     strict tenant/cell budgets.
  3. 0-ULP Exact `binary64` DGEMM/DGEMV Acceleration in `_raw()`:
     Since `MAX_DIM = 65536` and every coordinate lies in `[-32767, 32767]`, every partial
     absolute sum is `<= 65536 * 32767^2 = 7.036e13 < 2^53 = 9.007e15`, making IEEE-754
     `binary64` BLAS matrix multiplication bit-exact (0 ULP error) to `int64` while
     accelerating `N = 1,000` kernel rebuilds by ~50x.

Verified Lean 4.36.0 theorems in `lean/JubileeGhostRankD02.lean`.
Zero `assert` statements (`python -O -B` safe). Pure NumPy + stdlib runtime.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from itertools import permutations
from math import isqrt
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hybrid_memory import TwoWorldHybridMemory, extract_structured_ids

Q: int = 32767
NEG: int = -(1 << 62)
MAX_DIM: int = 65536
BITS: int = 47
DEFAULT_MAX_CELL_SIZE: int = 2048


def lattice(values: Any) -> np.ndarray:
    """Normalize a dyadic vector exactly and round components to Q15 ``<i2``, ties to even.

    Subtraction of two binary32/binary64 views may also be supplied as a 2-tuple ``(a, b)``.
    """
    def dyad(x: Any) -> list[tuple[int, int]]:
        a = np.asarray(x)
        if a.dtype not in (np.dtype("float32"), np.dtype("float64")) or a.ndim != 1:
            raise ValueError("expected a vector of binary32 or binary64")
        if not 0 < a.size <= MAX_DIM or not np.isfinite(a).all():
            raise ValueError("invalid dimension or coordinate")
        return [float(t).as_integer_ratio() for t in a]

    if type(values) is tuple:
        if len(values) != 2:
            raise ValueError("tuple view subtraction requires exactly two vectors")
        x, y = map(dyad, values)
        if len(x) != len(y):
            raise ValueError("inconsistent dimensions")
        den = max(max(b for _, b in x), max(b for _, b in y))
        z = [a * (den // b) - c * (den // d) for (a, b), (c, d) in zip(x, y)]
    else:
        x = dyad(values)
        den = max(b for _, b in x)
        z = [a * (den // b) for a, b in x]
    norm2 = sum(t * t for t in z)
    if not norm2:
        raise ValueError("undefined direction")

    def nearest(t: int) -> int:
        sq = (Q * t) ** 2
        lo = isqrt(sq // norm2)
        cmp = 4 * sq - (2 * lo + 1) ** 2 * norm2
        return (-1 if t < 0 else 1) * (lo + int(cmp > 0 or (cmp == 0 and lo % 2 == 1)))

    return np.asarray([nearest(t) for t in z], dtype="<i2")


def _views(x: Any, dim: int, bank: bool = False) -> np.ndarray:
    a = np.asarray(x)
    if (
        a.dtype.kind != "i"
        or a.ndim != 2 + int(bank)
        or a.shape[-2:] != (2, dim)
        or a.size == 0
        or int(a.min()) < -Q
        or int(a.max()) > Q
        or not bool(a.any(axis=-1).all())
    ):
        raise ValueError("require nonzero signed Q15 rows with shape (...,2,d)")
    b = np.array(a, dtype="<i2", order="C", copy=True)
    b.flags.writeable = False
    return b


def ghost_count(r: int) -> int:
    """Maximum number of hidden owners passing the uncorrected rank cutoff ``r``: ``F(r)``."""
    if type(r) is not int or r < 0:
        raise ValueError("bad rank")
    return 0 if r == 0 else r + (1 + isqrt(8 * r - 7)) // 2


def cutoffs(n: int, m: int, den: int) -> Tuple[int, int]:
    """Compute exact integer rank cutoffs ``(k_ghost, k_public)`` at level ``alpha = 1/den``."""
    if any(type(t) is not int or t < 0 for t in (n, m, den)) or den < 2:
        raise ValueError("invalid counts or inverse level")
    lo, hi = 0, (n + 1) // den + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ghost_count(mid) * den <= n + 1:
            lo = mid
        else:
            hi = mid
    return lo, (m + 1) // den


def _raw(
    a: np.ndarray,
    b: np.ndarray,
    *,
    _b_f64: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Exact two-view minimum Q15 inner product via 0-ULP bit-exact ``binary64`` DGEMM/DGEMV.

    For ``d <= MAX_DIM = 65536`` and coordinates in ``[-32767, 32767]``, every partial
    absolute sum is ``<= 65536 * 32767^2 = 7.036e13 < 2^53 = 9.007e15``, so IEEE-754
    ``binary64`` matrix multiplication is bit-exact with 0 ULP rounding error.
    """
    if a.ndim != 3 or b.ndim != 3 or a.shape[1] != 2 or b.shape[1] != 2 or a.shape[2] != b.shape[2]:
        raise ValueError("expected two-view arrays of shape (n, 2, d)")
    d = a.shape[2]
    if not 1 <= d <= MAX_DIM:
        raise ValueError("dimension exceeds exact binary64 DGEMV bound MAX_DIM")
    if a.dtype.kind != "i" or b.dtype.kind != "i":
        raise ValueError("integer Q15 arrays required")

    def dot_view(v: int) -> np.ndarray:
        af = np.ascontiguousarray(a[:, v], dtype=np.float64)
        bf = _b_f64[v] if _b_f64 is not None else np.ascontiguousarray(b[:, v], dtype=np.float64)
        return np.rint(af @ bf.T).astype(np.int64)

    return np.minimum(dot_view(0), dot_view(1))


def _singletons(x: np.ndarray) -> np.ndarray:
    """Strongest strictly positive uniquely scored witness per row.

    Deleting any other column cannot invalidate a singleton witness, even if a stronger
    tie breaks into a new singleton. Uses an O(N) fast check when the row maximum is
    already unique (or <= 0), falling back to exact sort-based duplicate elimination
    only for rows with top-score ties.
    """
    if x.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if x.shape[1] == 0:
        return np.zeros(x.shape[0], dtype=np.int64)
    row_max = x.max(axis=1)
    out = np.where(row_max > 0, row_max, 0).astype(np.int64, copy=False)
    pos_idx = np.flatnonzero(row_max > 0)
    if pos_idx.size == 0:
        return out
    sub = x[pos_idx]
    max_counts = np.count_nonzero(sub == row_max[pos_idx, None], axis=1)
    tied_mask = max_counts > 1
    if not bool(tied_mask.any()):
        return out
    tied_rows = pos_idx[tied_mask]
    y = np.sort(x[tied_rows], axis=1)
    same = y[:, 1:] == y[:, :-1]
    distinct = y > 0
    distinct[:, 1:] &= ~same
    distinct[:, :-1] &= ~same
    out[tied_rows] = np.where(distinct, y, 0).max(axis=1)
    return out


def _maxima(
    a: np.ndarray,
    docs: np.ndarray,
    floor: np.ndarray,
    own: bool = False,
    *,
    _docs_f64: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    out = np.empty(len(a), dtype=np.int64)
    chunk = 256
    for start in range(0, len(a), chunk):
        x = _raw(a[start : start + chunk], docs, _b_f64=_docs_f64) - floor
        if own:
            idx = np.arange(len(x))
            x[idx, start + idx] = NEG
        out[start : start + len(x)] = _singletons(x)
    return out


def _threshold(scores: np.ndarray, k: int) -> int:
    return int(np.partition(scores, len(scores) - k)[-k]) if k else -NEG


@dataclass(frozen=True)
class GhostDecision:
    """Internal GhostRank gating diagnostics (never serialize directly to untrusted callers)."""

    eligible: Tuple[str, ...]
    order: Tuple[str, ...]
    best: int
    ghost_rank: int
    public_rank: int
    isolated: bool


Decision = GhostDecision


class GhostKernel:
    """Immutable per-epoch exact GhostRank calibration kernel (bounded by ``max_cell_size``)."""

    def __init__(
        self,
        ids: Sequence[str],
        docs: Any,
        probes: Any,
        background: Any,
        guards: Any,
        den: int = 100,
        *,
        max_cell_size: int = DEFAULT_MAX_CELL_SIZE,
    ) -> None:
        if type(max_cell_size) is not int or max_cell_size < 1:
            raise ValueError("max_cell_size must be a positive int")
        self.max_cell_size = max_cell_size
        self.ids = tuple(ids)
        self.n = len(self.ids)
        if (
            not self.n
            or any(type(x) is not str or not x for x in self.ids)
            or self.ids != tuple(sorted(set(self.ids)))
        ):
            raise ValueError("canonical unique nonempty keys required")
        if self.n > max_cell_size:
            raise ValueError(
                f"GhostKernel cell size {self.n} exceeds max_cell_size={max_cell_size}; "
                "scope GhostRank per tenant or per cell to avoid O(N^2) rebuild blowup"
            )
        self.d = int(np.asarray(docs).shape[-1])
        if not 1 <= self.d <= MAX_DIM:
            raise ValueError("dimension")
        self.docs = _views(docs, self.d, True)
        h = _views(probes, self.d, True)
        p = _views(background, self.d, True)
        g = _views(guards, self.d, True)
        if len(self.docs) != self.n or len(h) != self.n:
            raise ValueError("need exactly one document and owner probe per key")

        docs_f64: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if self.n * self.d <= 8_000_000:
            d0 = np.ascontiguousarray(self.docs[:, 0], dtype=np.float64)
            d1 = np.ascontiguousarray(self.docs[:, 1], dtype=np.float64)
            d0.setflags(write=False)
            d1.setflags(write=False)
            docs_f64 = (d0, d1)
        self._docs_f64 = docs_f64

        kg, kp = cutoffs(self.n, len(p), den)
        self.floor = np.maximum(0, _raw(g, self.docs, _b_f64=docs_f64).max(axis=0))
        self.ghost = _maxima(h, self.docs, self.floor, own=True, _docs_f64=docs_f64)
        self.public = _maxima(p, self.docs, self.floor, _docs_f64=docs_f64)
        self.threshold = max(0, _threshold(self.ghost, kg), _threshold(self.public, kp))

    def decide(self, query: Any) -> GhostDecision:
        scores = _raw(_views(query, self.d)[None], self.docs, _b_f64=self._docs_f64)[0] - self.floor
        work = scores.copy()
        order: list[int] = []
        for _ in range(min(3, self.n)):
            i = int(work.argmax())
            order.append(i)
            work[i] = NEG
        z = int(scores[order[0]])
        ok = self.n >= 3 and scores[order[1]] < z and z > self.threshold
        eligible = (
            tuple(
                self.ids[i]
                for i in order
                if scores[i] > self.threshold and int(np.count_nonzero(scores == scores[i])) == 1
            )
            if ok
            else ()
        )
        return GhostDecision(
            eligible,
            tuple(self.ids[i] for i in order) if ok else (),
            z,
            1 + int(np.count_nonzero(self.ghost >= z)),
            1 + int(np.count_nonzero(self.public >= z)),
            bool(ok and scores[order[1]] <= 0),
        )


Kernel = GhostKernel


@dataclass(frozen=True)
class _Row:
    doc: np.ndarray
    probe: np.ndarray
    start: int
    stop: int
    role: str


def _frame(h: Any, blob: bytes) -> None:
    h.update(len(blob).to_bytes(8, "big"))
    h.update(blob)


class GhostRank:
    """Tenant-scoped / cell-scoped exact GhostRank facade over ``TwoWorldHybridMemory``.

    Enforces a strict ``max_cell_size`` capacity guard (default ``2048``) to keep exact
    ``O(N^2)`` leave-two-out ghost calibration bounded per tenant or per cell.

    Lock-Free Reader Snapshot protocol in ``answer()``:
      - Phase 1 (locked): sync with ``C*``, run ``_decide``, snapshot ``(rev, decision,
        masked_texts, spans_copy)``, then release ALL locks.
      - Phase 2 (unlocked): invoke ``reader(query, masked_tuple)`` across all 6 permutations.
        Concurrent writers (`hot_excise`, `enroll_fact`) and readers are never blocked.
      - Phase 3 (locked): re-acquire locks, require ``m.cstar.revision == rev`` (fail-closed
        ``return None`` on any concurrent mutation), verify ``m.cstar.is_live(winner_sid)``,
        and return the exact authorized live source field.
    """

    def __init__(
        self,
        memory: TwoWorldHybridMemory,
        *,
        background: Any,
        guards: Any,
        policy: str,
        den: int = 100,
        max_cell_size: int = DEFAULT_MAX_CELL_SIZE,
    ) -> None:
        d = memory.dense.dim
        if not 1 <= d <= MAX_DIM or type(policy) is not str or not policy:
            raise ValueError("dimension or policy")
        if type(max_cell_size) is not int or max_cell_size < 1:
            raise ValueError("max_cell_size must be a positive int")
        self._mem = memory
        self._d = d
        self._policy = policy.encode()
        self._bg = _views(background, d, True)
        self._guards = _views(guards, d, True)
        cutoffs(0, len(self._bg), den)
        self._den = den
        self._max_cell_size = max_cell_size
        self._rows: Dict[str, _Row] = {}
        self._kernel: Optional[GhostKernel] = None
        if memory.active_ids or memory.bm25.docs or memory.dense.vectors:
            raise ValueError("attach to an empty tenant store and replay enrollment")

    @property
    def max_cell_size(self) -> int:
        return self._max_cell_size

    def _sync(self) -> None:
        m = self._mem
        m._sync_cstar_locked()
        _, live, roles = m.cstar.snapshot_live_roles()
        for sid in tuple(self._rows):
            if (
                sid not in live
                or sid not in m.active_ids
                or roles.get(sid) != self._rows[sid].role
                or self._rows[sid].role in m.cstar.tombstoned_roles
            ):
                self._kernel = None
                del self._rows[sid]
        if self._rows.keys() != m.active_ids or self._rows.keys() != m.bm25.docs.keys():
            raise RuntimeError("unmanaged or inconsistent projection")

    def enroll_fact(
        self,
        sid: str,
        text: str,
        *,
        embedding: Any,
        views: Any,
        probe: Any,
        span: Tuple[int, int],
        role_key: Optional[str] = None,
    ) -> bool:
        m = self._mem
        if type(sid) is not str or not sid or type(text) is not str:
            raise ValueError("invalid source")
        start, stop = span
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= len(text)
            or not text[start:stop].strip()
            or text.count(text[start:stop]) != 1
            or text.find(text[start:stop]) != start
            or text.rfind(text[start:stop]) != start
            or not (text[:start] + text[stop:]).strip()
            or embedding is None
        ):
            raise ValueError("missing or ambiguous field")
        role = role_key if role_key is not None else f"skill_role:{sid}"
        row = _Row(_views(views, self._d), _views(probe, self._d), start, stop, role)
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            self._sync()
            if sid in self._rows:
                return False
            if len(self._rows) >= self._max_cell_size:
                raise ValueError(
                    f"GhostRank cell capacity exceeded (max_cell_size={self._max_cell_size}); "
                    "partition tenants or cells before enrolling additional facts"
                )
            committed = m.enroll_fact(sid, text, embedding=embedding, answer=text, role_key=role)
            if committed:
                self._rows[sid] = row
                self._kernel = None
            return committed

    def hot_excise(self, sid: str) -> bool:
        m = self._mem
        if type(sid) is not str or not sid:
            raise ValueError("invalid key")
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            self._kernel = None
            changed = m.hot_excise(sid)
            self._rows.pop(sid, None)
            self._sync()
            return changed

    def canonical_digest(self) -> str:
        m = self._mem
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            self._sync()
            h = hashlib.sha256(b"D02-GhostRank-v1\0")
            for blob in (
                m.canonical_digest().encode(),
                self._policy,
                str(self._den).encode(),
                str(self._d).encode(),
                self._bg.tobytes(),
                self._guards.tobytes(),
            ):
                _frame(h, blob)
            for sid in sorted(self._rows):
                r = self._rows[sid]
                for blob in (
                    sid.encode(),
                    r.role.encode(),
                    r.doc.tobytes(),
                    r.probe.tobytes(),
                    str(r.start).encode(),
                    str(r.stop).encode(),
                ):
                    _frame(h, blob)
            return h.hexdigest()

    def _decide(self, query: Any, features: Any) -> Optional[GhostDecision]:
        self._sync()
        if (
            type(query) is not str
            or not query.strip()
            or extract_structured_ids(query)
            or len(self._rows) < 3
        ):
            return None
        if self._kernel is None:
            ids = sorted(self._rows)
            self._kernel = GhostKernel(
                ids,
                [self._rows[i].doc for i in ids],
                [self._rows[i].probe for i in ids],
                self._bg,
                self._guards,
                self._den,
                max_cell_size=self._max_cell_size,
            )
        return self._kernel.decide(features)

    def inspect_gate(self, query: str, features: Any) -> Optional[GhostDecision]:
        """Trusted evaluator diagnostic gate."""
        m = self._mem
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            return self._decide(query, features)

    def answer(self, query: str, features: Any, reader: Callable[..., Any]) -> Optional[str]:
        """Fail-closed lock-free reader snapshot evaluation across all 6 candidate permutations.

        Acquires store locks ONLY to sync, gate, and snapshot masked candidates + ``C*``
        revision; releases ALL locks before calling ``reader(...)``; then re-acquires locks
        to enforce ``m.cstar.revision == rev`` and ``m.cstar.is_live(winner_sid)`` before
        returning the authorized source field. Any concurrent mutation or excision fails closed.
        """
        m = self._mem
        # Phase 1: Locked snapshot
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            decision = self._decide(query, features)
            if decision is None or not decision.eligible:
                return None
            rev = m.cstar.revision
            masked_texts: Dict[str, str] = {}
            spans_copy: Dict[str, Tuple[int, int]] = {}
            for sid in decision.order:
                r = self._rows[sid]
                t = m.bm25.docs[sid]
                masked_texts[sid] = t[: r.start] + "[VALUE]" + t[r.stop :]
                spans_copy[sid] = (r.start, r.stop)
            eligible = decision.eligible
            order_base = decision.order

        # Phase 2: Lock-free reader execution across all 6 permutations (ZERO locks held!)
        votes: Dict[str, int] = dict.fromkeys(eligible, 0)
        for order in permutations(order_base):
            choice = reader(query, tuple(masked_texts[i] for i in order))
            if choice is None:
                continue
            if type(choice) is not int or not 0 <= choice < 3:
                return None
            chosen_sid = order[choice]
            if chosen_sid in votes:
                votes[chosen_sid] += 1

        winner_sid: Optional[str] = None
        for sid, count in votes.items():
            if count >= 4:
                winner_sid = sid
                break
        if winner_sid is None:
            return None

        # Phase 3: Re-acquire locks and fail closed on any concurrent revision change or excision
        with m._lock, m.bm25._lock, m.dense._lock, m.cstar._lock:
            if m.cstar.revision != rev:
                return None
            if not m.cstar.is_live(winner_sid):
                return None
            r_live = self._rows.get(winner_sid)
            if r_live is None or winner_sid not in m.bm25.docs:
                return None
            start, stop = spans_copy[winner_sid]
            if (r_live.start, r_live.stop) != (start, stop):
                return None
            return m.bm25.docs[winner_sid][start:stop]


# ---------------------------------------------------------------------------
# Dynamic Singleton Calibration Oracle (Optional Incremental Maintenance)
# ---------------------------------------------------------------------------


class SingletonMax:
    """Sparse binary prefix tree tracking the maximum strictly positive singleton score."""

    def __init__(self) -> None:
        self._counts: Dict[int, int] = {}
        self._nodes: Dict[int, int] = {}

    def change(self, z: int, delta: int) -> None:
        if type(z) is not int or not -(1 << BITS) < z < (1 << BITS):
            raise ValueError("invalid lattice score")
        if type(delta) is not int or delta not in (-1, 1):
            raise ValueError("unit changes only")
        if z <= 0:
            return
        old = self._counts.get(z, 0)
        new = old + delta
        if new < 0:
            raise ValueError("absent score")
        if new:
            self._counts[z] = new
        else:
            del self._counts[z]
        flip = int(new == 1) - int(old == 1)
        if flip:
            p = (1 << BITS) + z
            while p:
                count = self._nodes.get(p, 0) + flip
                if count:
                    self._nodes[p] = count
                else:
                    del self._nodes[p]
                p >>= 1

    def maximum(self) -> int:
        if 1 not in self._nodes:
            return 0
        p = 1
        for _ in range(BITS):
            p <<= 1
            if p + 1 in self._nodes:
                p += 1
        return p - (1 << BITS)


class GhostCalibration:
    """Exact incremental calibration maintenance oracle for bounded GhostRank cells."""

    def __init__(self, m: int, *, max_cell_size: int = DEFAULT_MAX_CELL_SIZE) -> None:
        if type(m) is not int or m <= 0:
            raise ValueError("positive number of public rows required")
        if type(max_cell_size) is not int or max_cell_size < 1:
            raise ValueError("max_cell_size must be a positive int")
        self._max_cell_size = max_cell_size
        self._public = [SingletonMax() for _ in range(m)]
        self._owners: Dict[str, SingletonMax] = {}
        self._columns: Dict[str, Tuple[Dict[str, int], Tuple[int, ...]]] = {}

    def add(
        self,
        key: str,
        *,
        to_new: Dict[str, int],
        from_new: Dict[str, int],
        public: Sequence[int],
    ) -> None:
        if (
            type(key) is not str
            or not key
            or key in self._owners
            or to_new.keys() != self._owners.keys()
            or from_new.keys() != self._owners.keys()
            or len(public) != len(self._public)
        ):
            raise ValueError("inconsistent column")
        if len(self._owners) >= self._max_cell_size:
            raise ValueError(
                f"GhostCalibration capacity exceeded (max_cell_size={self._max_cell_size})"
            )
        values = [*to_new.values(), *from_new.values(), *public]
        if any(type(x) is not int or not -(1 << BITS) < x < (1 << BITS) for x in values):
            raise ValueError("bad score")
        h = SingletonMax()
        for j, row in self._owners.items():
            row.change(to_new[j], 1)
            h.change(from_new[j], 1)
            self._columns[j][0][key] = from_new[j]
        for row, z in zip(self._public, public):
            row.change(z, 1)
        self._columns[key] = (dict(to_new), tuple(public))
        self._owners[key] = h

    def drop(self, key: str) -> bool:
        if key not in self._owners:
            return False
        outgoing, public = self._columns.pop(key)
        del self._owners[key]
        for j, row in self._owners.items():
            row.change(outgoing[j], -1)
            del self._columns[j][0][key]
        for row, z in zip(self._public, public):
            row.change(z, -1)
        return True

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        g = [self._owners[k].maximum() for k in sorted(self._owners)]
        p = [s.maximum() for s in self._public]
        return np.array(g, dtype=np.int64), np.array(p, dtype=np.int64)


Calibration = GhostCalibration


# ---------------------------------------------------------------------------
# Zero-Label Deterministic View-0 Subject Extraction & Symmetric Two-View Builder
# ---------------------------------------------------------------------------

_SENTENCE_LEAD_STOP = frozenset(
    {
        "a", "about", "after", "all", "an", "and", "any", "are", "as", "at",
        "be", "before", "between", "by", "can", "concerning", "could", "describe",
        "did", "do", "does", "during", "each", "every", "explain", "find", "for",
        "from", "give", "has", "have", "how", "identify", "if", "in", "into", "is",
        "it", "its", "list", "may", "might", "must", "no", "not", "of", "on", "or",
        "our", "please", "provide", "regarding", "select", "shall", "should", "show",
        "tell", "that", "the", "their", "there", "these", "they", "this", "those",
        "through", "to", "under", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "whose", "why", "will", "with", "within",
        "would", "your",
    }
)

_SPAN_CONNECTORS = frozenset(
    {
        "of", "the", "and", "&", "in", "on", "to", "for", "a", "an", "at", "by",
        "de", "la", "del", "du", "da", "di", "van", "von", "al", "el",
    }
)

_LOWERCASE_STOP = _SENTENCE_LEAD_STOP | frozenset(
    {
        "after-hours", "alert", "alerts", "answer", "answers", "assigned", "been",
        "being", "business", "center", "centers", "desk", "desks", "direct",
        "directed", "dispatch", "dispatches", "emergencies", "emergency",
        "escalation", "escalations", "get", "gets", "go", "goes", "handle",
        "handles", "handled", "hours", "hub", "hubs", "incident", "incidents",
        "info", "information", "location", "locations", "manage", "managed",
        "manages", "night", "nighttime", "notice", "notices", "notification",
        "notifications", "office", "offices", "operational", "overnight",
        "protocol", "protocols", "receive", "receives", "received", "record",
        "records", "regional", "route", "routed", "routes", "routing", "sector",
        "send", "sends", "sent", "status", "system", "urgent", "value",
    }
)

_PREP_ENTITY_RE = re.compile(
    r"\b(?:for|at|of|from|regarding|concerning|about|within)\s+"
    r"(?:the\s+|a\s+|an\s+)?"
    r"([a-z0-9][a-z0-9'\-]*(?:\s+[a-z0-9][a-z0-9'\-]*){1,5})",
    re.IGNORECASE,
)

_LOWER_VERB_BOUNDARY = frozenset(
    {
        "are", "be", "can", "could", "did", "directed", "do", "does", "get",
        "gets", "go", "goes", "had", "handle", "handled", "handles", "has",
        "have", "is", "located", "managed", "manages", "may", "might", "must",
        "receive", "receives", "routed", "routes", "send", "sends", "sent",
        "should", "stored", "was", "were", "will", "would",
    }
)

_WORD_TOKEN_RE = re.compile(
    r"[^\W\d_](?:[\w'\u2019\-\.&]*[\w.])?|\d+(?:st|nd|rd|th|[A-Za-z])?\b",
    re.UNICODE,
)
_PLACEHOLDER_RE = re.compile(r"\[(?:VALUE|ENTITY)\]")
_POSSESSIVE_RE = re.compile(r"(?:'s|\u2019s)$")
_ABBREV_END_RE = re.compile(r"(?:\b[A-Za-z]\.|(?:Jr|Sr|Dr|St|Mr|Ms|Co|Inc|Ltd|vs)\.$)")


def _clean_token_punct(tok: str) -> str:
    s = tok.rstrip(",;:?!")
    if s.endswith(".") and not _ABBREV_END_RE.search(s):
        s = s.rstrip(".")
    return s


def _strip_possessive(phrase: str) -> str:
    s = phrase.strip(" ,;:?!\"'()[]")
    if s.endswith(".") and not _ABBREV_END_RE.search(s):
        s = s.rstrip(".")
    return _POSSESSIVE_RE.sub("", s).strip()


def _is_capitalized_entity_token(tok: str) -> bool:
    clean = _strip_possessive(_clean_token_punct(tok))
    if not clean:
        return False
    return clean[0].isupper() and any(ch.isalpha() for ch in clean)


def _is_numeric_title_token(tok: str) -> bool:
    clean = _strip_possessive(_clean_token_punct(tok))
    return bool(clean) and clean[0].isdigit() and all(ch.isalnum() for ch in clean)


def extract_prose_subjects(text: str, max_subjects: int = 2) -> Tuple[str, ...]:
    """Deterministically extract up to ``max_subjects`` ranked named prose subjects (zero-label).

    Handles Unicode names (``Leona Detiège``, ``Mustafa Keçeli``), multi-word titles with
    internal connectors, colons/commas, digits/ordinals (``Star Trek: First Contact``,
    ``William Murray, 1st Earl of Mansfield``, ``April 18``), abbreviations (``F.C.``, ``Jr.``),
    possessives (``George Rankin's`` -> ``George Rankin``), and lowercase fallback queries.
    Order-independent and pure-stdlib. Returns ``()`` on generic boilerplate prompts.
    """
    if type(text) is not str:
        raise ValueError("text must be str")
    if type(max_subjects) is not int or max_subjects < 1:
        raise ValueError("max_subjects must be positive int")
    cleaned = _PLACEHOLDER_RE.sub(" ", text).strip()
    if not cleaned:
        return ()

    # 1. Scan maximal Unicode proper-noun / title spans (strip stop words ONLY at sentence start).
    tokens = list(_WORD_TOKEN_RE.finditer(cleaned))
    spans: List[Tuple[int, int, int, int, str]] = []  # (word_cnt, non_start, char_len, -pos, phrase)
    n_tok = len(tokens)
    i = 0
    while i < n_tok:
        m = tokens[i]
        tok = _clean_token_punct(m.group(0))
        low = _strip_possessive(tok).lower()
        at_sent_start = i == 0 or bool(re.search(r"[.?!]\s*$", cleaned[: m.start()]))
        if not _is_capitalized_entity_token(tok) or (at_sent_start and low in _SENTENCE_LEAD_STOP):
            i += 1
            continue

        start_char = m.start()
        end_char = m.start() + len(tok)
        word_count = 1
        j = i + 1
        while j < n_tok:
            gap = cleaned[tokens[j - 1].end() : tokens[j].start()]
            # Hard boundaries always terminate a span; internal ':' or ',' continues if next token belongs to title/entity.
            if any(ch in gap for ch in ".?!;\n()[]"):
                break
            has_soft_punct = (":" in gap) or ("," in gap)
            nxt = _clean_token_punct(tokens[j].group(0))
            nxt_low = _strip_possessive(nxt).lower()
            if _is_capitalized_entity_token(nxt) or _is_numeric_title_token(nxt):
                end_char = tokens[j].start() + len(nxt)
                word_count += 1
                j += 1
            elif nxt_low in _SPAN_CONNECTORS and not has_soft_punct:
                # Allow up to 2 consecutive lowercase title connectors (e.g. "of the", "to the")
                # provided a capitalized/numeric entity token follows cleanly.
                k = j
                ok_conn = True
                while k < n_tok and (k - j) < 2:
                    if k > j and any(ch in cleaned[tokens[k - 1].end() : tokens[k].start()] for ch in ".?!,;:\n()[]"):
                        ok_conn = False
                        break
                    tk = _clean_token_punct(tokens[k].group(0))
                    if _strip_possessive(tk).lower() in _SPAN_CONNECTORS:
                        k += 1
                    else:
                        break
                if (
                    ok_conn
                    and k < n_tok
                    and not any(ch in cleaned[tokens[k - 1].end() : tokens[k].start()] for ch in ".?!,;:\n()[]")
                    and (
                        _is_capitalized_entity_token(_clean_token_punct(tokens[k].group(0)))
                        or _is_numeric_title_token(_clean_token_punct(tokens[k].group(0)))
                    )
                ):
                    nxt_after = _clean_token_punct(tokens[k].group(0))
                    end_char = tokens[k].start() + len(nxt_after)
                    word_count += (k - j) + 1
                    j = k + 1
                else:
                    break
            elif has_soft_punct and nxt_low in _SPAN_CONNECTORS:
                # Handle "The Good, the Bad, the Weird" where ", the Bad" follows a comma!
                if (
                    j + 1 < n_tok
                    and not any(ch in cleaned[tokens[j].end() : tokens[j + 1].start()] for ch in ".?!,;:\n()[]")
                    and _is_capitalized_entity_token(_clean_token_punct(tokens[j + 1].group(0)))
                ):
                    nxt2 = _clean_token_punct(tokens[j + 1].group(0))
                    end_char = tokens[j + 1].start() + len(nxt2)
                    word_count += 2
                    j += 2
                else:
                    break
            else:
                break

        phrase = _strip_possessive(cleaned[start_char:end_char])
        if phrase and (word_count >= 2 or phrase.lower() not in _SENTENCE_LEAD_STOP):
            spans.append((word_count, 0 if at_sent_start else 1, len(phrase), -start_char, phrase))
        i = j

    if spans:
        spans.sort(reverse=True)
        out: List[str] = []
        seen_low: set[str] = set()
        for wc, non_start, _, _, phrase in spans:
            pl = phrase.lower()
            if pl in seen_low:
                continue
            if wc >= 2 or non_start == 1 or pl not in _LOWERCASE_STOP:
                seen_low.add(pl)
                out.append(phrase)
                if len(out) >= max_subjects:
                    break
        if out:
            return tuple(out)

    # 2. Deterministic fallback for all-lowercase prose queries.
    best_lower = ""
    best_lower_score = (0, 0)
    for m in _PREP_ENTITY_RE.finditer(cleaned):
        raw_words = m.group(1).split()
        kept: List[str] = []
        for w in raw_words:
            wl = _strip_possessive(w).lower()
            if wl in _LOWER_VERB_BOUNDARY:
                break
            kept.append(_strip_possessive(w))
        while kept and kept[-1].lower() in _SENTENCE_LEAD_STOP:
            kept.pop()
        non_stop = [w for w in kept if w.lower() not in _LOWERCASE_STOP]
        if len(kept) >= 2 and len(non_stop) >= 2:
            cand = " ".join(kept)
            score = (len(non_stop), len(cand))
            if score > best_lower_score:
                best_lower_score = score
                best_lower = cand
    return (best_lower,) if best_lower else ()


def extract_prose_subject(text: str) -> str:
    """Deterministically extract the primary named prose subject phrase (zero-label).

    Order-independent and pure-stdlib. Returns ``""`` on generic boilerplate prompts
    that contain no specific entity subject (so guard prompts cleanly calibrate hubs).
    """
    subs = extract_prose_subjects(text, max_subjects=1)
    return subs[0] if subs else ""


def format_value_blind_reader_prompt(
    query: str,
    masked_cands: Tuple[str, str, str],
    *,
    strict_entity_contrast: bool = False,
) -> str:
    """Build a zero-label 6-permutation value-blind multiple-choice prompt.

    Defaults to concise mode (``strict_entity_contrast=False``), which preserves high
    zero-lexical-overlap paraphrase recall on frozen instruct models. Set
    ``strict_entity_contrast=True`` to opt into strict literal-attribute wording when
    higher abstention bias is desired over paraphrase recall.
    """
    if type(query) is not str or not query.strip():
        raise ValueError("nonempty query str required")
    if len(masked_cands) != 3 or any(type(c) is not str for c in masked_cands):
        raise ValueError("masked_cands must be a 3-tuple of strings")
    if strict_entity_contrast:
        header = (
            "Select which masked record answers the exact question below. "
            "BOTH the exact entity/organization name (including any geographic prefix or modifier) "
            "AND the specific attribute or relation asked MUST match. "
            "If the entity name differs even by one modifier word, or the record describes a different attribute, "
            "reply N. Reply ONLY with a single letter: A, B, C, or N.\n"
        )
    else:
        header = (
            "Select which masked record answers the question. Reply ONLY with A, B, C, or N (None).\n"
        )
    return (
        f"{header}"
        f"Question: {query}\n"
        f"A: {masked_cands[0]}\n"
        f"B: {masked_cands[1]}\n"
        f"C: {masked_cands[2]}\n"
        "Answer:"
    )


def make_subject_masked_shell(
    text: str,
    subject: str,
    placeholder: str = "[ENTITY]",
) -> str:
    """Replace occurrences of ``subject`` in ``text`` with ``placeholder`` (deterministic).

    Returns ``""`` when ``subject`` is empty or not present in ``text``.
    """
    if type(text) is not str or type(subject) is not str or type(placeholder) is not str:
        raise ValueError("text, subject, and placeholder must be str")
    subj = subject.strip()
    if not subj or not placeholder:
        return ""
    pattern = re.compile(r"(?<!\w)" + re.escape(subj) + r"(?!\w)", re.IGNORECASE)
    replaced, count = pattern.subn(placeholder, text)
    if count == 0 or replaced == text:
        return ""
    return replaced


def build_owner_probe_text(masked_text: str, *, subject: Optional[str] = None) -> str:
    """Build a canonical domain-agnostic question-side owner probe ``H_i`` from a masked source.

    Matches D02 GhostRank's conformal calibration formulation (question-form owner probe
    constructed solely from survivor ``i``'s masked record without using any answer tokens or
    evaluation query templates).
    """
    if type(masked_text) is not str or not masked_text.strip():
        raise ValueError("nonempty masked_text str required")
    subj = subject.strip() if subject is not None else extract_prose_subject(masked_text)
    if not subj:
        return masked_text
    return f"What record applies to {subj}?"


def build_two_view_texts(
    text: str,
    *,
    subject: Optional[str] = None,
    answer_span: Optional[Tuple[int, int]] = None,
    value_placeholder: str = "[VALUE]",
    entity_placeholder: str = "[ENTITY]",
) -> Tuple[str, str, str]:
    """Build matched, leak-free ``(view0_subject, view1_full, view1_shell)`` text triples.

    - If ``answer_span=(start, stop)`` is supplied (document/probe side), masks out the
      answer value FIRST so answer tokens never leak into View-0 or View-1.
    - View-0 aligns documents, owner probes, and queries strictly in the extracted subject
      embedding space.
    - View-1 subtracts each sentence's own subject-masked shell ``text.replace(subject, '[ENTITY]')``
      so both query phrasing AND document-specific domain boilerplate cancel out cleanly.
    - Generic boilerplate prompts without a named subject return ``(base_text, base_text, "")``.
    """
    if type(text) is not str or not text.strip():
        raise ValueError("nonempty text str required")
    base = text
    if answer_span is not None:
        start, stop = answer_span
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(text):
            raise ValueError("invalid answer_span")
        base = text[:start] + value_placeholder + text[stop:]

    subj = subject.strip() if subject is not None else extract_prose_subject(base)
    if not subj:
        return base, base, ""
    shell = make_subject_masked_shell(base, subj, entity_placeholder)
    return subj, base, shell


def encode_two_view_q15(
    embed_fn: Callable[[Sequence[str]], Any],
    texts: Sequence[str],
    *,
    subjects: Optional[Sequence[Optional[str]]] = None,
    answer_spans: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
    value_placeholder: str = "[VALUE]",
    entity_placeholder: str = "[ENTITY]",
) -> np.ndarray:
    """Batch-encode prose texts into exact Q15 two-view arrays ``(N, 2, dim)`` via ``embed_fn``.

    Deduplicates all unique strings in sorted canonical order so batch encoding is 100%
    deterministic and ``Hot == Cold`` invariant regardless of input ordering.
    """
    n = len(texts)
    if n == 0:
        raise ValueError("texts must be nonempty")
    if subjects is not None and len(subjects) != n:
        raise ValueError("subjects length must match texts length")
    if answer_spans is not None and len(answer_spans) != n:
        raise ValueError("answer_spans length must match texts length")

    triples: List[Tuple[str, str, str]] = []
    uniq_set: set[str] = set()
    for i, txt in enumerate(texts):
        s_i = None if subjects is None else subjects[i]
        sp_i = None if answer_spans is None else answer_spans[i]
        v0, v1_full, v1_shell = build_two_view_texts(
            txt,
            subject=s_i,
            answer_span=sp_i,
            value_placeholder=value_placeholder,
            entity_placeholder=entity_placeholder,
        )
        triples.append((v0, v1_full, v1_shell))
        uniq_set.add(v0)
        uniq_set.add(v1_full)
        if v1_shell:
            uniq_set.add(v1_shell)

    uniq_sorted = sorted(uniq_set)
    emb_mat = np.asarray(embed_fn(uniq_sorted))
    if emb_mat.ndim != 2 or emb_mat.shape[0] != len(uniq_sorted):
        raise ValueError("embed_fn must return 2D array with shape (len(texts), dim)")
    dim = int(emb_mat.shape[1])
    if not 1 <= dim <= MAX_DIM:
        raise ValueError("invalid embedding dimension")
    if emb_mat.dtype not in (np.dtype("float32"), np.dtype("float64")):
        emb_mat = emb_mat.astype(np.float64)
    emb_map: Dict[str, np.ndarray] = {s: emb_mat[idx] for idx, s in enumerate(uniq_sorted)}

    out = np.empty((n, 2, dim), dtype="<i2")
    for i, (v0, v1_full, v1_shell) in enumerate(triples):
        out[i, 0] = lattice(emb_map[v0])
        if v1_shell:
            e_full = emb_map[v1_full]
            e_shell = emb_map[v1_shell]
            if not np.array_equal(e_full, e_shell):
                out[i, 1] = lattice((e_full, e_shell))
            else:
                out[i, 1] = lattice(e_full)
        else:
            out[i, 1] = lattice(emb_map[v1_full])
    out.setflags(write=False)
    return out


# ---------------------------------------------------------------------------
# O(N)-Memory Exact CHORD-Accelerated GhostRank Calibration & Universal Chat Reader
# ---------------------------------------------------------------------------


def calibrate_ghost_scores_chord(
    doc_views_i16: np.ndarray,
    probe_views_i16: np.ndarray,
    doc_bias_i64: np.ndarray,
    *,
    native_lib: Optional[Any] = None,
) -> Tuple[np.ndarray, int]:
    """Compute exact counterfactual ghost scores ``g_i = M(H_i, S \\ {i})`` in ``O(N)`` memory.

    Uses bare-metal C99 OpenMP ``chord_ghost_calibrate_exact_c99`` (View-0 ``hi8`` exact pruning
    proved lossless by ``JubileeChordD01.chord_ghost_min_view_ub_sound``) with a bit-identical
    chunked pure-NumPy fallback when no C99 compiler is available.
    Returns ``(g_scores_i64, total_refined_pairs)``.
    """
    import ctypes as _ct
    from .chord_index import _pack_hi8_adaptive_per_row, load_native_chord_lib

    def _has_nested_bool(obj: Any) -> bool:
        if isinstance(obj, (bool, np.bool_)):
            return True
        if isinstance(obj, (list, tuple)):
            return any(_has_nested_bool(x) for x in obj)
        return False

    def _validate_strict_int_array(raw: Any, name: str, *, lo: int, hi: int) -> np.ndarray:
        if isinstance(raw, np.ma.MaskedArray):
            raise ValueError(f"{name} must not be a MaskedArray")
        if not isinstance(raw, np.ndarray) and _has_nested_bool(raw):
            raise ValueError(f"{name} must not contain boolean values")
        arr = np.asarray(raw)
        if arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"{name} must have strict integer dtype, got {arr.dtype}")
        if arr.size > 0:
            mn = int(arr.min())
            mx = int(arr.max())
            if mn < lo or mx > hi:
                raise ValueError(f"{name} values [{mn}, {mx}] out of bounds [{lo}, {hi}]")
        return arr

    raw_docs = _validate_strict_int_array(doc_views_i16, "doc_views_i16", lo=-Q, hi=Q)
    raw_probes = _validate_strict_int_array(probe_views_i16, "probe_views_i16", lo=-Q, hi=Q)
    raw_bias = _validate_strict_int_array(
        doc_bias_i64, "doc_bias_i64", lo=-(1 << 63), hi=(1 << 63) - 1
    )
    if raw_docs.ndim != 3 or raw_docs.shape[1] != 2 or raw_probes.shape != raw_docs.shape:
        raise ValueError("doc_views_i16 and probe_views_i16 must have identical shape (N, 2, d)")
    n, _, d = raw_docs.shape
    if not (1 <= d <= MAX_DIM):
        raise ValueError(f"dimension d={d} out of valid range [1, {MAX_DIM}]")
    if raw_bias.ndim != 1 or raw_bias.shape != (n,):
        raise ValueError("doc_bias_i64 must have shape (N,)")
    if n <= 1:
        return np.zeros(n, dtype=np.int64), 0

    docs = np.ascontiguousarray(raw_docs, dtype=np.int16)
    probes = np.ascontiguousarray(raw_probes, dtype=np.int16)
    bias = np.ascontiguousarray(raw_bias, dtype=np.int64)

    d0 = np.ascontiguousarray(docs[:, 0, :], dtype=np.int16)
    d1 = np.ascontiguousarray(docs[:, 1, :], dtype=np.int16)
    p0 = np.ascontiguousarray(probes[:, 0, :], dtype=np.int16)
    p1 = np.ascontiguousarray(probes[:, 1, :], dtype=np.int16)

    lib = native_lib if native_lib is not None else load_native_chord_lib()
    if lib is not None and hasattr(lib, "chord_ghost_calibrate_exact_c99"):
        h8, sh, sqh, sqe = _pack_hi8_adaptive_per_row(d0, lib)
        out_g = np.empty(n, dtype=np.int64)
        tot_ref = _ct.c_uint64(0)
        rc = lib.chord_ghost_calibrate_exact_c99(
            h8.ctypes.data,
            sh.ctypes.data,
            sqh.ctypes.data,
            sqe.ctypes.data,
            d0.ctypes.data,
            d1.ctypes.data,
            bias.ctypes.data,
            p0.ctypes.data,
            p1.ctypes.data,
            int(n),
            int(d),
            out_g.ctypes.data,
            _ct.byref(tot_ref),
        )
        if rc == 0:
            return out_g, int(tot_ref.value)

    # Exact O(N)-memory chunked pure-NumPy fallback (bit-identical to O(N^2) oracle)
    d0_f64 = d0.astype(np.float64)
    d1_f64 = d1.astype(np.float64)
    out_g = np.empty(n, dtype=np.int64)
    tile = min(n, max(1, 2_000_000 // max(1, n)))
    for start in range(0, n, tile):
        stop = min(n, start + tile)
        s0 = np.rint(p0[start:stop].astype(np.float64) @ d0_f64.T).astype(np.int64)
        s1 = np.rint(p1[start:stop].astype(np.float64) @ d1_f64.T).astype(np.int64)
        # Overflow/underflow-free exact saturation matching C99 `chord_sub_pos_sat` (`W2-09-S04-F06`)
        ms_ord = np.minimum(s0, s1).astype(np.uint64) ^ np.uint64(0x8000000000000000)
        br_ord = bias[None, :].astype(np.uint64) ^ np.uint64(0x8000000000000000)
        diff_u64 = np.where(ms_ord > br_ord, ms_ord, br_ord) - br_ord
        adj = np.minimum(diff_u64, np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64)
        for loc in range(stop - start):
            row = adj[loc]
            row[start + loc] = 0
            pos = row[row > 0]
            if pos.size == 0:
                out_g[start + loc] = 0
                continue
            vals, cnts = np.unique(pos, return_counts=True)
            sing = vals[cnts == 1]
            out_g[start + loc] = int(sing[-1]) if sing.size > 0 else 0
    return out_g, n * (n - 1)


def format_value_blind_reader_messages(
    query: str,
    masked_cands: Tuple[str, str, str],
    *,
    strict_entity_contrast: bool = False,
) -> List[Dict[str, str]]:
    """Build standard chat-template messages ``[{"role": "system"}, {"role": "user"}]``
    for any frozen instruction-tuned LLM (Qwen, Llama, Gemma, Mistral, OpenAI/Anthropic).
    """
    if type(query) is not str or not query.strip():
        raise ValueError("nonempty query str required")
    if len(masked_cands) != 3 or any(type(c) is not str for c in masked_cands):
        raise ValueError("masked_cands must be a 3-tuple of strings")
    if strict_entity_contrast:
        sys_msg = (
            "You are a strict entity-matching record selector. Select A, B, or C ONLY if the record "
            "refers to the EXACT same named entity (including every modifier/prefix word) AND answers "
            "the asked question (paraphrases are valid when the meaning matches). If the entity name "
            "differs or the record does not answer the question, reply N. Output ONLY one letter: A, B, C, or N."
        )
    else:
        sys_msg = (
            "You select which masked record (A, B, or C) answers the user's question about the exact "
            "same named entity. Paraphrased wording is valid if it refers to the exact same entity and "
            "answers the question; if the entity differs even by a prefix/modifier word, or none of the "
            "records answer the question, reply N. Output ONLY a single letter: A, B, C, or N."
        )
    user_msg = (
        f"Question: {query}\n"
        f"A: {masked_cands[0]}\n"
        f"B: {masked_cands[1]}\n"
        f"C: {masked_cands[2]}\n"
        "Reply with ONLY one letter (A, B, C, or N):"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


# Fixed, domain-agnostic synthetic probes (fictional astronomy stations) for zero-label
# model-family abstention calibration (ZERO overlap with PopQA or industrial corpora!).
_SYNTHETIC_CAL_PROBES: Tuple[Tuple[bool, str, Tuple[str, str, str]], ...] = (
    (
        True,
        "Which relay receives telemetry from Boreal Pulsar Array?",
        (
            "Telemetry packets from Boreal Pulsar Array are forwarded to [VALUE].",
            "Telemetry packets from Austral Pulsar Array are forwarded to [VALUE].",
            "Maintenance logs for Zephyr Comet Array are stored at [VALUE].",
        ),
    ),
    (
        True,
        "Who leads operations at Cetus Orbit Station?",
        (
            "Daily maintenance at Vela Orbit Station is audited by [VALUE].",
            "Operations at Cetus Orbit Station are directed by [VALUE].",
            "Cryogenic fuel at Draco Orbit Station is supplied by [VALUE].",
        ),
    ),
    (
        True,
        "What is Lyra Kepler's profession?",
        (
            "According to records, Orion Kepler worked primarily as a [VALUE].",
            "According to records, Cygnus Vega worked primarily as a [VALUE].",
            "According to records, Lyra Kepler worked primarily as a [VALUE].",
        ),
    ),
    (
        True,
        "Where do emergency signals for Boreal Pulsar Array go?",
        (
            "Urgent alerts for Boreal Pulsar Array are routed overnight to [VALUE].",
            "Urgent alerts for Western Pulsar Array are routed overnight to [VALUE].",
            "Urgent alerts for Central Quasar Array are routed overnight to [VALUE].",
        ),
    ),
    (
        False,
        "Which relay receives telemetry from Southern Pulsar Array?",
        (
            "Telemetry packets from Boreal Pulsar Array are forwarded to [VALUE].",
            "Telemetry packets from Austral Pulsar Array are forwarded to [VALUE].",
            "Telemetry packets from Eastern Pulsar Array are forwarded to [VALUE].",
        ),
    ),
    (
        False,
        "Where do emergency signals for Highland Pulsar Array go?",
        (
            "Urgent alerts for Boreal Pulsar Array are routed overnight to [VALUE].",
            "Urgent alerts for Western Pulsar Array are routed overnight to [VALUE].",
            "Urgent alerts for Central Pulsar Array are routed overnight to [VALUE].",
        ),
    ),
    (
        False,
        "What is the annual parking fee at Cetus Orbit Station?",
        (
            "Operations at Cetus Orbit Station are directed by [VALUE].",
            "Operations at Vela Orbit Station are directed by [VALUE].",
            "Operations at Draco Orbit Station are directed by [VALUE].",
        ),
    ),
    (
        False,
        "What is Cassiopeia Novak's profession?",
        (
            "According to records, Lyra Kepler worked primarily as a [VALUE].",
            "According to records, Orion Kepler worked primarily as a [VALUE].",
            "According to records, Cygnus Vega worked primarily as a [VALUE].",
        ),
    ),
)


def calibrate_reader_abstain_bias(
    score_fn: Callable[[str, Tuple[str, str, str]], Tuple[float, float, float, float]],
) -> float:
    """Zero-label abstention logit-bias calibration for ANY frozen LLM family.

    Evaluates ``score_fn(query, masked_cands) -> (logit_A, logit_B, logit_C, logit_N)``
    on 8 fixed, domain-agnostic synthetic astronomy probes (4 positive + 4 near-clone /
    wrong-predicate negatives) and centers ``n_bias`` at the midpoint between the model's
    positive margin and negative margin so adding ``n_bias`` to ``logit_N`` aligns Qwen,
    Llama, Gemma, and Mistral readers without touching any eval or corpus data.
    """
    pos_margins: List[float] = []
    neg_margins: List[float] = []
    for is_pos, q, cands in _SYNTHETIC_CAL_PROBES:
        s_a, s_b, s_c, s_n = score_fn(q, cands)
        vals = (float(s_a), float(s_b), float(s_c), float(s_n))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("calibrate_reader_abstain_bias received non-finite reader score")
        margin = max(vals[0], vals[1], vals[2]) - vals[3]
        if not math.isfinite(margin):
            raise ValueError("calibrate_reader_abstain_bias computed non-finite margin")
        if is_pos:
            pos_margins.append(margin)
        else:
            neg_margins.append(margin)
    pos_lo = float(np.percentile(pos_margins, 25))
    neg_hi = float(np.percentile(neg_margins, 75))
    bias = 0.5 * (pos_lo + neg_hi)
    if not math.isfinite(bias):
        raise ValueError("calibrate_reader_abstain_bias computed non-finite bias")
    return float(max(-12.0, min(12.0, bias)))


class CalibratedValueBlindReader:
    """Zero-label self-calibrating value-blind reader adapter for ``GhostRank.answer``."""

    def __init__(
        self,
        score_fn: Callable[[str, Tuple[str, str, str]], Tuple[float, float, float, float]],
        *,
        n_bias: Optional[float] = None,
    ) -> None:
        self._score_fn = score_fn
        if n_bias is None:
            self.n_bias: float = calibrate_reader_abstain_bias(score_fn)
        else:
            if isinstance(n_bias, bool):
                raise ValueError("n_bias must be a finite real number, not bool")
            nb = float(n_bias)
            if not math.isfinite(nb):
                raise ValueError("n_bias must be finite")
            self.n_bias = nb

    def __call__(self, query: str, masked_cands: Tuple[str, str, str]) -> Optional[int]:
        s_a, s_b, s_c, s_n = self._score_fn(query, masked_cands)
        raw = (float(s_a), float(s_b), float(s_c), float(s_n))
        if not all(math.isfinite(v) for v in raw):
            return None
        adj_n = raw[3] + self.n_bias
        if not math.isfinite(adj_n):
            return None
        # Fail-closed abstention on exact ties with abstain logit `adj_n` or top-candidate ties (`W2-09-S04-F07`)
        cands = (raw[0], raw[1], raw[2])
        best_c = max(cands)
        if best_c <= adj_n or cands.count(best_c) != 1:
            return None
        return cands.index(best_c)


__all__ = [
    "Q",
    "NEG",
    "MAX_DIM",
    "BITS",
    "DEFAULT_MAX_CELL_SIZE",
    "lattice",
    "ghost_count",
    "cutoffs",
    "GhostDecision",
    "Decision",
    "GhostKernel",
    "Kernel",
    "GhostRank",
    "SingletonMax",
    "GhostCalibration",
    "Calibration",
    "extract_prose_subject",
    "extract_prose_subjects",
    "format_value_blind_reader_prompt",
    "format_value_blind_reader_messages",
    "calibrate_reader_abstain_bias",
    "CalibratedValueBlindReader",
    "calibrate_ghost_scores_chord",
    "make_subject_masked_shell",
    "build_owner_probe_text",
    "build_two_view_texts",
    "encode_two_view_q15",
]
