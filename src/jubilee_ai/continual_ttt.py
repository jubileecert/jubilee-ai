"""Jubilee v2.0 — Continual-TTT: Exact O(s log T) Span-Excisable Streaming Memory (`CTT1`).

Integrates the kernel-verified `ContinualTTTVerified.lean` (45 theorems) reference primitives
with a high-throughput, Two-World-governed (`D_audit ->> D_serve`) streaming session
(`ContinualTTTSession`) supporting sticky `C*` span tombstones, Epoch-0 orthogonal hidden-state
sketching, exact Bareiss rational ridge + 2-state non-affine 12-age dyadic surprise window,
and bit-exact `Hot == Cold` verification.

Zero `assert` statements (`python -O` safe) and 100% pure-NumPy + Python stdlib at import time.
"""
from __future__ import annotations

from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import hashlib
import math
import struct
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .audit_ledger import CStarTwoPhaseSemilattice

Q = 1 << 12
LAMBDA = Q * Q // 256
H = 12
MAX_T = 1_000_000
CAP = (1 << 63) - 1


def require(ok: Any, msg: str = "invalid input") -> None:
    if not ok:
        raise ValueError(msg)


def integer(x: Any, low: int, high: int) -> int:
    require(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_, Enum)))
    require(low <= int(x) <= high)
    return int(x)


def _reject_masked_or_bool_seq(obj: Any, name: str, seen: Optional[Set[int]] = None, depth: int = 0) -> None:
    require(depth <= 64, f"{name} exceeded maximum nesting depth")
    require(not isinstance(obj, np.ma.MaskedArray), f"MaskedArray forbidden in {name}")
    require(not isinstance(obj, (bool, np.bool_, Enum)), f"bool/Enum forbidden in {name}")
    if isinstance(obj, np.ndarray):
        require(obj.dtype != np.bool_, f"bool ndarray forbidden in {name}")
        if obj.dtype == object and obj.size > 0:
            for item in obj.flat:
                _reject_masked_or_bool_seq(item, name, seen=seen, depth=depth + 1)
        return
    require(not isinstance(obj, (str, bytes, bytearray, memoryview)), f"non-numeric type forbidden in {name}")
    if isinstance(obj, AbcSequence):
        s = set() if seen is None else seen
        oid = id(obj)
        require(oid not in s, f"cyclic container forbidden in {name}")
        s.add(oid)
        try:
            for item in obj:
                _reject_masked_or_bool_seq(item, name, seen=s, depth=depth + 1)
        finally:
            s.remove(oid)


def quantize(x: Any) -> np.ndarray:
    """Exact exponent shift and ties-to-even for finite binary inputs in [-1, 1]."""
    _reject_masked_or_bool_seq(x, "quantize")
    a = np.asarray(x)
    require(a.ndim == 1 and a.dtype.kind == "f" and a.itemsize <= 8)
    require(np.isfinite(a).all() and (np.abs(a) <= 1).all())
    return np.rint(a.astype(np.float64) * Q).astype(np.int64)


def codes(x: Sequence[Any], n: int) -> np.ndarray:
    require(len(x) == n)
    return np.array([integer(i, -Q, Q) for i in x], dtype=np.int64)


def checked_l1(rows: Sequence[Any], prior: int = 0) -> int:
    """Generic scalar symmetric-L1 budget admission in unbounded host integers."""
    spent = abs(integer(prior, -CAP, CAP))
    for z in rows:
        spent += abs(integer(z, -CAP, CAP))
        require(spent <= CAP, "symmetric L1 budget exceeded")
    return spent


@dataclass(frozen=True)
class Row:
    dst: int
    shift: int
    active: tuple


def compose(u: Tuple[Row, ...], v: Tuple[Row, ...]) -> Tuple[Row, ...]:
    out = []
    for left in u:
        right = v[left.dst]
        moved = tuple(
            (age + right.shift, gain, outer)
            for age, gain, outer in left.active
            if age + right.shift < H
        )
        out.append(Row(right.dst, min(H, left.shift + right.shift), right.active + moved))
    return tuple(out)


def _as_immutable_bytes_i64(arr: np.ndarray) -> np.ndarray:
    """Return a genuinely immutable bytes-backed int64 view that `.setflags(write=True)` cannot reopen (`W05-A29-R2-F05`)."""
    c = np.ascontiguousarray(arr, dtype=np.int64)
    return np.frombuffer(c.tobytes(), dtype=np.int64).reshape(c.shape)


def _as_immutable_bytes_f64(arr: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(arr, dtype=np.float64)
    return np.frombuffer(c.tobytes(), dtype=np.float64).reshape(c.shape)


@dataclass(frozen=True)
class Summary:
    z: np.ndarray  # (d+p, d), bytes-backed immutable int64 [KK^T; VK^T]
    veto: int
    table: Tuple[Row, ...]

    def __post_init__(self) -> None:
        # Isolate owned bytes-backed immutable arrays so `.setflags(write=True)` can NEVER reopen storage (`W05-A29-R2-F05`).
        object.__setattr__(self, "z", _as_immutable_bytes_i64(self.z))
        frozen_rows: List[Row] = []
        for r in self.table:
            frozen_act = [(age, gain, _as_immutable_bytes_i64(outer)) for age, gain, outer in r.active]
            frozen_rows.append(Row(r.dst, r.shift, tuple(frozen_act)))
        object.__setattr__(self, "table", tuple(frozen_rows))


def identity(d: int, p: int) -> Summary:
    return Summary(np.zeros((d + p, d), dtype=np.int64), 0, (Row(0, 0, ()), Row(1, 0, ())))


def singleton(event: Tuple[Sequence[Any], Sequence[Any], int], d: int, p: int) -> Summary:
    k_raw, v_raw, veto_raw = event
    k, v = codes(k_raw, d), codes(v_raw, p)
    veto = integer(veto_raw, 0, 1)
    z = np.outer(np.concatenate((k, v)), k)
    rows = []
    for state in (0, 1):
        surprise = int(abs(int(v[0]) - (2 * state - 1) * int(k[0])) > Q // 2)
        rows.append(Row(state ^ surprise, 2 - surprise, ((0, 1 + surprise, z[d:]),)))
    return Summary(z, veto, tuple(rows))


def merge(u: Summary, v: Summary) -> Summary:
    return Summary(u.z + v.z, u.veto + v.veto, compose(u.table, v.table))


def window(s: Summary, start: int = 0) -> Tuple[int, np.ndarray]:
    d = s.z.shape[1]
    out = np.zeros_like(s.z[d:])
    row = s.table[start]
    for age, gain, outer in row.active:
        out += outer * (gain << (H - 1 - age))
    return row.dst, out


@dataclass(frozen=True)
class Node:
    data: Summary
    left: Node | None = None
    right: Node | None = None


def data(node: Node | None, unit: Summary) -> Summary:
    return node.data if node is not None else unit


def branch(left: Node | None, right: Node | None, unit: Summary) -> Node | None:
    if left is None and right is None:
        return None
    return Node(merge(data(left, unit), data(right, unit)), left, right)


def insert(node: Node | None, i: int, a: int, b: int, leaf: Node, unit: Summary) -> Node:
    if b - a == 1:
        require(node is None)
        return leaf
    mid = (a + b) // 2
    l, r = (None, None) if node is None else (node.left, node.right)
    if i < mid:
        l = insert(l, i, a, mid, leaf, unit)
    else:
        r = insert(r, i, mid, b, leaf, unit)
    res = branch(l, r, unit)
    require(res is not None)
    return res  # type: ignore[return-value]


def clear(node: Node | None, lo: int, hi: int, a: int, b: int, unit: Summary) -> Tuple[Node | None, int]:
    if node is None or b <= lo or hi <= a:
        return node, 1
    if lo <= a and b <= hi:
        return None, 1
    mid = (a + b) // 2
    l, nl = clear(node.left, lo, hi, a, mid, unit)
    r, nr = clear(node.right, lo, hi, mid, b, unit)
    return branch(l, r, unit), 1 + nl + nr


class Index:
    """Segment-tree audit index supporting O(log T) append and O(s log T) span excision."""

    def __init__(self, d: int, p: int, capacity: int) -> None:
        self.d, self.p = integer(d, 1, 128), integer(p, 1, 128)
        self.limit = integer(capacity, 1, MAX_T)
        self.width = 1 << (self.limit - 1).bit_length()
        self.unit = identity(d, p)
        self.node: Node | None = None
        self.n = 0

    @property
    def summary(self) -> Summary:
        return data(self.node, self.unit)

    def append(self, e: Tuple[Sequence[Any], Sequence[Any], int]) -> None:
        require(self.n < self.limit)
        leaf = Node(singleton(e, self.d, self.p))
        self.node = insert(self.node, self.n, 0, self.width, leaf, self.unit)
        self.n += 1

    def erase(self, spans: Sequence[Tuple[int, int]]) -> int:
        root, visits = self.node, 0
        for lo, hi in spans:
            lo_i, hi_i = integer(lo, 0, self.n), integer(hi, 0, self.n)
            require(lo_i <= hi_i)
            root, work = clear(root, lo_i, hi_i, 0, self.width, self.unit)
            visits += work
        self.node = root
        return visits


def subtract(
    z: np.ndarray,
    veto: int,
    postings: Sequence[Tuple[Sequence[Any], Sequence[Any], int]],
    d: int,
    p: int,
) -> Tuple[np.ndarray, int]:
    """Class-I commutative cancellation for certified fresh distinct postings."""
    out = z.copy()
    for e in postings:
        delta = singleton(e, d, p)
        out -= delta.z
        veto -= delta.veto
    require(veto >= 0)
    return out, veto


def bareiss(z: np.ndarray) -> Tuple[Tuple[Fraction, ...], ...]:
    """Exact fraction-free Bareiss solve `(G + LAMBDA * I) X = B^T` over unbounded Python ints."""
    d = z.shape[1]
    p = len(z) - d
    a = [
        [int(z[i, j]) + LAMBDA * int(i == j) for j in range(d)]
        + [int(z[d + j, i]) for j in range(p)]
        for i in range(d)
    ]
    den = 1
    for col in range(d - 1):
        pivot = a[col][col]
        require(pivot > 0, "SPD pivot")
        for i in range(col + 1, d):
            for j in range(col + 1, d + p):
                value, rem = divmod(pivot * a[i][j] - a[i][col] * a[col][j], den)
                require(rem == 0, "non-exact Bareiss division")
                a[i][j] = value
            a[i][col] = 0
        den = pivot
    result = []
    for j in range(p):
        x = [Fraction(0)] * d
        for i in reversed(range(d)):
            require(a[i][i] > 0)
            x[i] = (Fraction(a[i][d + j]) - sum(a[i][k] * x[k] for k in range(i + 1, d))) / a[i][i]
        result.append(tuple(x))
    return tuple(result)


def scores(
    ridge: Tuple[Tuple[Fraction, ...], ...],
    recency: np.ndarray,
    q: Sequence[Any],
) -> Tuple[Fraction, ...]:
    """Exact hybrid rational logits prior to single final IEEE-754 binary64 decode."""
    q_list = codes(q, len(ridge[0])).tolist()
    return tuple(
        sum(
            (c + Fraction(int(w), 4 * Q * Q * (1 << H))) * x
            for c, w, x in zip(row, recent, q_list)
        )
        / Q
        for row, recent in zip(ridge, recency)
    )


def wire(values: Sequence[Any]) -> bytes:
    a = tuple(float(x) for x in values)
    require(all(map(math.isfinite, a)))
    return struct.pack("<" + "d" * len(a), *(v if v else 0.0 for v in a))


def predict(s: Summary, q: Sequence[Any]) -> bytes:
    if s.veto:
        return b"DENY"
    return wire(scores(bareiss(s.z), window(s)[1], q))


def snapshot(s: Summary) -> bytes:
    """Canonical `CTT1` serving snapshot (`D_serve`). Strips all audit tree positions, gaps, & tombstones."""
    state, w = window(s)
    d = s.z.shape[1]
    return (
        struct.pack("<4sHHIB", b"CTT1", d, len(w), s.veto, state)
        + s.z.astype("<i8", copy=False).tobytes()
        + w.astype("<i8", copy=False).tobytes()
    )


_MAX_CTT1_W_ABS: int = 2 * ((1 << H) - 1) * Q * Q  # 137,405,399,040 exact worst-case 12-age window bound
# Exact Cauchy-Schwarz energy ceiling for 12-age dyadic window rows:
# sum_{age=0}^{H-1} (2 * 2^(H-1-age) * Q)^2 = Q^2 * 4 * (4^H - 1) / 3
_MAX_CTT1_W_ENERGY_CAP: int = (Q * Q) * ((4 * ((1 << (2 * H)) - 1)) // 3)


def _verify_symmetric_psd_exact_int(g_mat: np.ndarray) -> bool:
    """Exact fraction-free/rational pivoted LDL^T PSD test for symmetric integer matrix `G >= 0` (`VF-0069`)."""
    d = int(g_mat.shape[0])
    m: List[List[Fraction]] = [[Fraction(int(g_mat[i, j])) for j in range(d)] for i in range(d)]
    for k in range(d):
        # Diagonal non-negativity is necessary for PSD
        piv = k
        max_diag = m[k][k]
        for i in range(k, d):
            if m[i][i] < 0:
                return False
            if m[i][i] > max_diag:
                max_diag = m[i][i]
                piv = i
        if max_diag == 0:
            # For PSD, any zero diagonal forces its entire remaining row/col to be zero
            for i in range(k, d):
                for j in range(k, d):
                    if m[i][j] != 0:
                        return False
            return True
        if piv != k:
            m[k], m[piv] = m[piv], m[k]
            for row in m:
                row[k], row[piv] = row[piv], row[k]
        dk = m[k][k]
        pivot_row = [m[k][j] for j in range(k + 1, d)]
        for i in range(k + 1, d):
            mik = m[i][k]
            if mik == 0:
                continue
            factor = mik / dk
            for idx_j, j in enumerate(range(k + 1, d)):
                m[i][j] -= factor * pivot_row[idx_j]
    return True


def decode_ctt1_snapshot(blob: bytes) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Parse and cryptographically/algebraically validate a `CTT1` serving snapshot (`VF-0069`)."""
    require(isinstance(blob, (bytes, bytearray)) and len(blob) >= 13, "truncated CTT1 header")
    magic, d, p, veto, state = struct.unpack("<4sHHIB", blob[:13])
    require(magic == b"CTT1" and 1 <= d <= 128 and 1 <= p <= 128 and state in (0, 1), "bad CTT1 header")
    require(0 <= int(veto) <= MAX_T, "CTT1 veto count out of range")
    z_bytes = (d + p) * d * 8
    w_bytes = p * d * 8
    require(len(blob) == 13 + z_bytes + w_bytes, "CTT1 payload length mismatch")
    z = _as_immutable_bytes_i64(np.frombuffer(blob, dtype="<i8", count=(d + p) * d, offset=13).reshape(d + p, d))
    w = _as_immutable_bytes_i64(np.frombuffer(blob, dtype="<i8", count=p * d, offset=13 + z_bytes).reshape(p, d))

    max_z = MAX_T * Q * Q
    # Direct signed min/max bounds (NEVER `np.abs(int64)` where `abs(INT64_MIN)` wraps negative, `W05-A29-R2-F20`)!
    require(int(np.min(z)) >= -max_z and int(np.max(z)) <= max_z, "CTT1 z entry exceeds MAX_T * Q^2")
    require(
        int(np.min(w)) >= -_MAX_CTT1_W_ABS and int(np.max(w)) <= _MAX_CTT1_W_ABS,
        "CTT1 window entry exceeds exact 12-age bound",
    )
    g_mat = z[:d, :]
    b_mat = z[d:, :]
    require(np.array_equal(g_mat, g_mat.T), "CTT1 Gram matrix G is not symmetric")
    for j in range(d):
        gjj = int(g_mat[j, j])
        require(0 <= gjj <= max_z, "CTT1 Gram diagonal out of range")
        for r in range(p):
            brj = int(b_mat[r, j])
            require(brj * brj <= max_z * gjj, "CTT1 B violates Cauchy-Schwarz against Gram diagonal")
            wrj = int(w[r, j])
            require(wrj * wrj <= _MAX_CTT1_W_ENERGY_CAP * gjj, "CTT1 W violates Cauchy-Schwarz against Gram diagonal")
    require(_verify_symmetric_psd_exact_int(g_mat), "CTT1 Gram matrix G failed exact PSD verification")
    # Row-wise exact Schur-complement PSD verification over range(G) for BOTH B and W (`W05-A30-R2-F02`):
    # [[G, row^T], [row, cap]] >= 0 rejects impossible cross-terms & window stats outside range(G)!
    g_list = [[int(g_mat[i, j]) for j in range(d)] for i in range(d)]

    def _verify_augmented_row_psd(row_vec: np.ndarray, energy_cap: int) -> bool:
        aug = np.zeros((d + 1, d + 1), dtype=object)
        for ii in range(d):
            for jj in range(d):
                aug[ii, jj] = g_list[ii][jj]
        for jj in range(d):
            rv = int(row_vec[jj])
            aug[d, jj] = rv
            aug[jj, d] = rv
        aug[d, d] = int(energy_cap)
        return _verify_symmetric_psd_exact_int(aug)

    for r in range(p):
        require(_verify_augmented_row_psd(b_mat[r], max_z), "CTT1 B row violates exact Gram Schur-PSD bound")
        require(
            _verify_augmented_row_psd(w[r], _MAX_CTT1_W_ENERGY_CAP),
            "CTT1 W row violates exact Gram Schur-PSD bound",
        )
    return z, w, int(veto), int(state)


def predict_from_ctt1_snapshot(blob: bytes, q: Sequence[Any]) -> bytes:
    """Evaluate `predict` strictly from a `CTT1` serving snapshot (`0` access to `D_audit` tree)."""
    z, w, veto, _ = decode_ctt1_snapshot(blob)
    if veto > 0:
        return b"DENY"
    return wire(scores(bareiss(z), w, q))


class Forest:
    """Binary-counter chronological audit forest: amortized O(1) append, O(s log T) span excision."""

    def __init__(self, d: int, p: int, capacity: int = MAX_T) -> None:
        self.d, self.p = integer(d, 1, 128), integer(p, 1, 128)
        self.limit = integer(capacity, 1, MAX_T)
        self.unit = identity(self.d, self.p)
        self.summary = self.unit
        self.packs: List[Tuple[int, Node | None]] = []
        self.n = 0
        self.append_merges = 0

    def append(self, event: Tuple[Sequence[Any], Sequence[Any], int]) -> None:
        require(self.n < self.limit)
        x = singleton(event, self.d, self.p)
        # Non-mutating suffix walk builds carry off-line before publishing atomically (`VF-0175`).
        new_summary = merge(self.summary, x)
        merges_delta = 1
        width: int = 1
        root: Node | None = Node(x)
        idx = len(self.packs) - 1
        while idx >= 0 and self.packs[idx][0] == width:
            _, left = self.packs[idx]
            root = branch(left, root, self.unit)
            width *= 2
            merges_delta += 1
            idx -= 1
        new_packs = self.packs[: idx + 1] + [(width, root)]
        self.summary = new_summary
        self.packs = new_packs
        self.n += 1
        self.append_merges += merges_delta

    def erase(self, spans: Sequence[Tuple[int, int]]) -> int:
        pending, visits = self.packs, 0
        for lo, hi in spans:
            lo_i, hi_i = integer(lo, 0, self.n), integer(hi, 0, self.n)
            require(lo_i <= hi_i)
            start = 0
            nxt: List[Tuple[int, Node | None]] = []
            for width, root in pending:
                result, cost = clear(root, lo_i, hi_i, start, start + width, self.unit)
                nxt.append((width, result))
                visits += cost
                start += width
            pending = nxt
        if pending is not self.packs:
            rebuilt = self.unit
            for _, root in pending:
                rebuilt = merge(rebuilt, data(root, self.unit))
            self.summary, self.packs = rebuilt, pending
        return visits


class ContinualTTTSession:
    """Two-World (`D_audit ->> D_serve`) Streaming Continual-TTT Session for LLMs & Vectors.

    Projects arbitrary `d_model`-dimensional hidden states onto an immutable Epoch-0 sign-canonical
    orthonormal sketch `(P_k: d_model -> d_key, P_v: d_model -> d_val)`, streams token/episode
    updates into a `Forest` chronological audit index (`O(1)` amortized append), enforces sticky
    `C*` episode/span tombstones (`O(s log T)` span excision), and serves strictly through
    the `CTT1` snapshot quotient (`0` position or tombstone leakage).
    """

    def __init__(
        self,
        d_model: int,
        d_key: int = 16,
        d_val: int = 16,
        *,
        capacity: int = MAX_T,
        epoch0_seed: int = 20260200,
        cstar: Optional[CStarTwoPhaseSemilattice] = None,
        retain_audit_events: bool = True,
        check_cstar: bool = True,
        update_cstar: bool = True,
    ) -> None:
        self.d_model = integer(d_model, 1, 65536)
        self.d_key = integer(d_key, 1, min(128, self.d_model))
        self.d_val = integer(d_val, 1, min(128, self.d_model))
        self.forest = Forest(self.d_key, self.d_val, capacity=capacity)
        self.cstar = cstar if cstar is not None else CStarTwoPhaseSemilattice()
        require(type(check_cstar) is bool and type(update_cstar) is bool, "check_cstar and update_cstar must be bool")
        self.check_cstar: bool = check_cstar
        self.update_cstar: bool = update_cstar

        # Immutable bytes-backed Epoch-0 sign-canonical QR sketches (`W05-A29-R2-F05`)
        rng = np.random.default_rng(integer(epoch0_seed, 0, (1 << 62) - 1))
        qk, rk = np.linalg.qr(rng.standard_normal((self.d_model, self.d_key)))
        qv, rv = np.linalg.qr(rng.standard_normal((self.d_model, self.d_val)))
        self.proj_k = _as_immutable_bytes_f64(qk * np.where(np.diag(rk) < 0.0, -1.0, 1.0))
        self.proj_v = _as_immutable_bytes_f64(qv * np.where(np.diag(rv) < 0.0, -1.0, 1.0))

        # Audit-only metadata (NEVER exported to serving snapshot!).
        # When `retain_audit_events=True` (default, for `verify_hot_eq_cold`), erased slots are
        # immediately scrubbed to `None` on excision so zero erased payloads survive in RAM.
        # Set `retain_audit_events=False` for strict `O(s log T)` memory-minimal span erasure.
        self._retain_audit_events = bool(retain_audit_events)
        self._span_ranges: Dict[str, List[Tuple[int, int]]] = {}
        self._span_roles: Dict[str, str] = {}
        self._audit_events: List[Optional[Tuple[List[int], List[int], int]]] = []
        self._erased_positions: set[int] = set()
        self._tombstoned_skill_digests: set[str] = set()
        self._tombstoned_role_digests: set[str] = set()
        self._pending_excise_spans: set[str] = set()
        self._lock = threading.RLock()
        self._fenced_reason: Optional[str] = None

    @staticmethod
    def _tombstone_skill_digest(span_id: str) -> str:
        return hashlib.sha256(b"JUBILEE-TTT-TOMB-SKILL:" + span_id.encode("utf-8")).hexdigest()

    @staticmethod
    def _tombstone_role_digest(role_key: str) -> str:
        return hashlib.sha256(b"JUBILEE-TTT-TOMB-ROLE:" + role_key.encode("utf-8")).hexdigest()

    def __getstate__(self) -> Dict[str, Any]:
        with self._lock:
            # Forbid serializing/cloning a fenced session (`W2-09-S06-F07`)
            self._assert_not_fenced()
            self._sync_cstar_locked()
            st = dict(self.__dict__)
            st.pop("_lock", None)
            # Strip ALL plaintext excised/tombstoned/graduated/refused keys & roles from serialized
            # pickle state so excised span IDs (e.g. b'victim') NEVER appear in pickle.dumps(),
            # while preserving sticky re-enrollment rejection via SHA-256 digests (`v10.3.2`).
            skill_digests = set(self._tombstoned_skill_digests)
            role_digests = set(self._tombstoned_role_digests)
            cstar_clean = CStarTwoPhaseSemilattice()
            with self.cstar._lock:
                live_roles_by_skill = dict(self.cstar.skill_roles)
                term_skills = self.cstar.tombstoned_skills | self.cstar.graduated_skills
                raw_dead_roles = (
                    set(self.cstar.tombstoned_roles)
                    | {
                        rk
                        for rk, claims in self.cstar.role_claims.items()
                        if claims and (claims & term_skills)
                    }
                )
                # Exclude any skill whose role is tombstoned (explicit, CRDT-derived, or digest) so
                # excised/role-tombstoned span IDs NEVER leak into pickle.dumps() (`W5-02-S06-F01`).
                live_skills = {
                    sid
                    for sid in self.cstar.active_skills
                    if sid not in term_skills
                    and sid not in self.cstar.sticky_refused_skills
                    and sid not in self.cstar.refused_history
                    and self._tombstone_skill_digest(sid) not in skill_digests
                    and live_roles_by_skill.get(sid, f"ttt_span:{sid}") not in raw_dead_roles
                    and self._tombstone_role_digest(live_roles_by_skill.get(sid, f"ttt_span:{sid}")) not in role_digests
                }
                dead_skills = (
                    set(self.cstar.tombstoned_skills)
                    | set(self.cstar.graduated_skills)
                    | set(self.cstar.sticky_refused_skills)
                    | set(self.cstar.refused_history)
                    | (set(self.cstar.enrolled_ever) - live_skills)
                    | (set(self.cstar.active_skills) - live_skills)
                )
                live_roles = {live_roles_by_skill[s] for s in live_skills if s in live_roles_by_skill}
                dead_roles = raw_dead_roles | (set(self.cstar.role_claims.keys()) - live_roles)
                for sid in sorted(live_skills):
                    cstar_clean.enroll(sid, role_key=live_roles_by_skill.get(sid))
                for sid in dead_skills:
                    skill_digests.add(self._tombstone_skill_digest(sid))
                for rk in dead_roles:
                    role_digests.add(self._tombstone_role_digest(rk))
            st["cstar"] = cstar_clean
            st["_erased_positions"] = set()
            st["_tombstoned_skill_digests"] = skill_digests
            st["_tombstoned_role_digests"] = role_digests
            st["_pending_excise_spans"] = set()
            return st

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "check_cstar"):
            self.check_cstar = True
        if not hasattr(self, "update_cstar"):
            self.update_cstar = True
        if not hasattr(self, "_span_roles"):
            self._span_roles = {}
        if not hasattr(self, "_tombstoned_skill_digests"):
            self._tombstoned_skill_digests = set()
        if not hasattr(self, "_tombstoned_role_digests"):
            self._tombstoned_role_digests = set()
        if not hasattr(self, "_pending_excise_spans"):
            self._pending_excise_spans = set()
        self._lock = threading.RLock()

    def _assert_not_fenced(self) -> None:
        if self._fenced_reason is not None:
            raise RuntimeError(f"TTT_SERVING_FENCED: {self._fenced_reason}")

    def _cstar_dead_snapshot_locked(self) -> Tuple[set[str], set[str]]:
        with self.cstar._lock:
            term_skills = self.cstar.tombstoned_skills | self.cstar.graduated_skills
            dead_skills = set(
                term_skills | self.cstar.sticky_refused_skills | self.cstar.refused_history
            )
            dead_roles = set(self.cstar.tombstoned_roles) | {
                rk
                for rk, claims in self.cstar.role_claims.items()
                if claims and (claims & term_skills)
            }
        return dead_skills, dead_roles

    def _sync_cstar_locked(self) -> None:
        """Synchronize against external excisions/tombstones/graduations on a shared C* authority (`VF-0070`)."""
        dead_skills, dead_roles = self._cstar_dead_snapshot_locked()
        stale_spans = [
            sid
            for sid in list(self._span_ranges.keys())
            if sid in dead_skills
            or self._tombstone_skill_digest(sid) in self._tombstoned_skill_digests
            or self._span_roles.get(sid, f"ttt_span:{sid}") in dead_roles
            or self._tombstone_role_digest(self._span_roles.get(sid, f"ttt_span:{sid}")) in self._tombstoned_role_digests
        ]
        for sid in stale_spans:
            spans = list(self._span_ranges.get(sid, []))
            if spans:
                self.forest.erase(spans)
                if self._retain_audit_events:
                    for lo, hi in spans:
                        for pos in range(lo, hi):
                            if 0 <= pos < len(self._audit_events):
                                self._audit_events[pos] = None
                            self._erased_positions.add(pos)
            self._span_ranges.pop(sid, None)
            self._span_roles.pop(sid, None)
            self._pending_excise_spans.discard(sid)

    def _project_and_quantize(self, vec: np.ndarray, proj: np.ndarray) -> np.ndarray:
        _reject_masked_or_bool_seq(vec, "d_model vector")
        raw = np.asarray(vec)
        # Reject datetime64('NaT'), bool, str, object before casting to float64 (`VF-0045`).
        require(raw.dtype.kind in ("f", "i", "u"), f"bad d_model vector dtype {raw.dtype}")
        a = np.asarray(raw, dtype=np.float64)
        require(a.ndim == 1 and a.shape[0] == self.d_model and np.isfinite(a).all(), "bad d_model vector")
        # Scale-invariant infinity-norm normalization prevents norm overflow for ||a||_2 >= 1.34e154 (`VF-0045`).
        m = float(np.max(np.abs(a)))
        if m > 0.0:
            scaled = a / m
            nrm_s = float(np.linalg.norm(scaled))
            unit_a = scaled / nrm_s if (math.isfinite(nrm_s) and nrm_s > 0.0) else np.zeros_like(a)
        else:
            unit_a = np.zeros_like(a)
        sketched = np.clip(unit_a @ proj, -1.0, 1.0)
        return quantize(sketched)

    def _resolve_span_cstar_locked(
        self,
        span_id: str,
        *,
        role_key: Optional[str],
        eff_check_cstar: bool,
        eff_update_cstar: bool,
    ) -> Tuple[bool, str, bool]:
        """Validate span eligibility under `self.cstar._lock` WITHOUT mutating C*; returns `(allowed, resolved_rk, need_enroll)`."""
        rk_explicit = role_key
        if rk_explicit is not None:
            require(isinstance(rk_explicit, str) and bool(rk_explicit.strip()), "nonempty role_key required")
        default_rk = f"ttt_span:{span_id}"
        if not eff_check_cstar:
            return True, (rk_explicit or default_rk), False
        if (
            span_id in self.cstar.tombstoned_skills
            or span_id in self.cstar.graduated_skills
            or span_id in self.cstar.sticky_refused_skills
            or span_id in self.cstar.refused_history
            or self._tombstone_skill_digest(span_id) in self._tombstoned_skill_digests
        ):
            return False, default_rk, False
        if span_id in self.cstar.active_skills:
            existing_rk = self.cstar.skill_roles.get(span_id)
            if rk_explicit is not None:
                if (
                    existing_rk != rk_explicit
                    or self.cstar._is_role_tombstoned_locked(rk_explicit)
                    or self._tombstone_role_digest(rk_explicit) in self._tombstoned_role_digests
                ):
                    return False, rk_explicit, False
                return True, rk_explicit, False
            if not eff_update_cstar:
                # Passive-sync mode (`W2-11-S03-F06`): honor the ledger-owned role without stealing or mutating C*
                resolved_rk = existing_rk or default_rk
                if (
                    self.cstar._is_role_tombstoned_locked(resolved_rk)
                    or self._tombstone_role_digest(resolved_rk) in self._tombstoned_role_digests
                ):
                    return False, resolved_rk, False
                return True, resolved_rk, False
            if (
                existing_rk != default_rk
                or self.cstar._is_role_tombstoned_locked(default_rk)
                or self._tombstone_role_digest(default_rk) in self._tombstoned_role_digests
            ):
                # Active-mutating default mode preserves W05-A29-R2-F04 non-TTT role isolation
                return False, default_rk, False
            return True, default_rk, False
        rk = rk_explicit or default_rk
        if self.cstar._is_role_tombstoned_locked(rk) or self._tombstone_role_digest(rk) in self._tombstoned_role_digests:
            return False, rk, False
        allowed, _ = self.cstar.check_sticky_guard(span_id, role_key=rk)
        if not allowed:
            return False, rk, False
        return True, rk, eff_update_cstar

    def ingest_step(
        self,
        h_key: np.ndarray,
        h_val: np.ndarray,
        *,
        span_id: Optional[str] = None,
        safety_veto: int = 0,
        role_key: Optional[str] = None,
        check_cstar: Optional[bool] = None,
        update_cstar: Optional[bool] = None,
    ) -> bool:
        """Append one streaming token/step update atomically; returns False if `span_id` is tombstoned in `C*`."""
        # Validate ALL inputs BEFORE mutating C* or forest (`VF-0046`).
        v_flag = integer(safety_veto, 0, 1)
        if span_id is not None:
            require(isinstance(span_id, str) and bool(span_id.strip()), "nonempty span_id required")
        eff_check = self.check_cstar if check_cstar is None else bool(check_cstar)
        eff_update = self.update_cstar if update_cstar is None else bool(update_cstar)
        qk = self._project_and_quantize(h_key, self.proj_k).tolist()
        qv = self._project_and_quantize(h_val, self.proj_v).tolist()
        with self._lock:
            self._assert_not_fenced()
            self._sync_cstar_locked()
            require(self.forest.n < self.forest.limit, "ContinualTTTSession forest capacity exhausted")
            with self.cstar._lock:
                resolved_rk = f"ttt_span:{span_id}" if span_id is not None else ""
                need_enroll = False
                if span_id is not None:
                    allowed, resolved_rk, need_enroll = self._resolve_span_cstar_locked(
                        span_id,
                        role_key=role_key,
                        eff_check_cstar=eff_check,
                        eff_update_cstar=eff_update,
                    )
                    if not allowed:
                        return False
                pos = self.forest.n
                self.forest.append((qk, qv, v_flag))
                if self._retain_audit_events:
                    self._audit_events.append((qk, qv, v_flag))
                if span_id is not None:
                    if need_enroll:
                        ok, _ = self.cstar.enroll(span_id, role_key=resolved_rk)
                        if not ok:
                            raise RuntimeError(f"Unexpected C* enroll rejection for verified span {span_id!r}")
                    self._span_roles[span_id] = resolved_rk
                    ranges = self._span_ranges.setdefault(span_id, [])
                    if ranges and ranges[-1][1] == pos:
                        ranges[-1] = (ranges[-1][0], pos + 1)
                    else:
                        ranges.append((pos, pos + 1))
                return True

    def ingest_batch(
        self,
        H_keys: np.ndarray,
        H_vals: np.ndarray,
        *,
        span_id: Optional[str] = None,
        safety_vetoes: Optional[Sequence[int]] = None,
        role_key: Optional[str] = None,
        check_cstar: Optional[bool] = None,
        update_cstar: Optional[bool] = None,
    ) -> int:
        """Atomically validate and ingest a `[T_chunk, d_model]` batch; returns admitted token count."""
        if span_id is not None:
            require(isinstance(span_id, str) and bool(span_id.strip()), "nonempty span_id required")
        _reject_masked_or_bool_seq(H_keys, "H_keys")
        _reject_masked_or_bool_seq(H_vals, "H_vals")
        eff_check = self.check_cstar if check_cstar is None else bool(check_cstar)
        eff_update = self.update_cstar if update_cstar is None else bool(update_cstar)
        raw_hk = np.asarray(H_keys)
        raw_hv = np.asarray(H_vals)
        require(raw_hk.dtype.kind in ("f", "i", "u") and raw_hv.dtype.kind in ("f", "i", "u"), "bad batch dtype")
        hk = np.asarray(raw_hk, dtype=np.float64)
        hv = np.asarray(raw_hv, dtype=np.float64)
        require(hk.ndim == 2 and hv.ndim == 2 and hk.shape == (len(hk), self.d_model) and hv.shape == hk.shape)
        veto_seq = [0] * len(hk) if safety_vetoes is None else [integer(v, 0, 1) for v in safety_vetoes]
        require(len(veto_seq) == len(hk))
        # Pre-project ALL rows before committing ANY token or C* enrollment (`VF-0046`)!
        pre_events = [
            (
                self._project_and_quantize(hk[i], self.proj_k).tolist(),
                self._project_and_quantize(hv[i], self.proj_v).tolist(),
                veto_seq[i],
            )
            for i in range(len(hk))
        ]
        with self._lock:
            self._assert_not_fenced()
            self._sync_cstar_locked()
            require(self.forest.n + len(pre_events) <= self.forest.limit, "batch exceeds ContinualTTTSession capacity")
            if not pre_events:
                return 0
            # Hold self.cstar._lock across eligibility check + forest append + deferred C* enroll (`W2-09-S06-F07`, `W2-11-S03-F06`)
            with self.cstar._lock:
                resolved_rk = f"ttt_span:{span_id}" if span_id is not None else ""
                need_enroll = False
                if span_id is not None:
                    allowed, resolved_rk, need_enroll = self._resolve_span_cstar_locked(
                        span_id,
                        role_key=role_key,
                        eff_check_cstar=eff_check,
                        eff_update_cstar=eff_update,
                    )
                    if not allowed:
                        return 0
                # Snapshot forest & audit state so an interrupted batch leaves ZERO live orphan prefix & ZERO C* orphan (`W05-A29-R2-F03`, `W2-09-S06-F07`)!
                orig_summary = self.forest.summary
                orig_packs = list(self.forest.packs)
                orig_n = self.forest.n
                orig_merges = self.forest.append_merges
                orig_audit_len = len(self._audit_events)
                start_pos = self.forest.n
                try:
                    for qk, qv, v_flag in pre_events:
                        self.forest.append((qk, qv, v_flag))
                        if self._retain_audit_events:
                            self._audit_events.append((qk, qv, v_flag))
                except Exception:
                    self.forest.summary = orig_summary
                    self.forest.packs = orig_packs
                    self.forest.n = orig_n
                    self.forest.append_merges = orig_merges
                    if self._retain_audit_events:
                        del self._audit_events[orig_audit_len:]
                    raise
                end_pos = self.forest.n
                if span_id is not None:
                    if need_enroll:
                        ok, _ = self.cstar.enroll(span_id, role_key=resolved_rk)
                        if not ok:
                            self.forest.summary = orig_summary
                            self.forest.packs = orig_packs
                            self.forest.n = orig_n
                            self.forest.append_merges = orig_merges
                            if self._retain_audit_events:
                                del self._audit_events[orig_audit_len:]
                            return 0
                    self._span_roles[span_id] = resolved_rk
                    ranges = self._span_ranges.setdefault(span_id, [])
                    if ranges and ranges[-1][1] == start_pos:
                        ranges[-1] = (ranges[-1][0], end_pos)
                    else:
                        ranges.append((start_pos, end_pos))
                return len(pre_events)

    def excise_span(self, span_id: str, *, update_cstar: Optional[bool] = None) -> int:
        """Tombstone `span_id` in sticky `C*` (when `update_cstar=True`) and excise all its token spans in `O(s log T)` (`VF-0176`)."""
        require(isinstance(span_id, str) and bool(span_id.strip()), "nonempty span_id required")
        eff_update = self.update_cstar if update_cstar is None else bool(update_cstar)
        with self._lock:
            prev_fence = self._fenced_reason
            if eff_update:
                self.cstar.excise(span_id)
            spans = list(self._span_ranges.get(span_id, []))
            if not spans:
                self._span_ranges.pop(span_id, None)
                self._span_roles.pop(span_id, None)
                self._pending_excise_spans.discard(span_id)
                # Re-evaluate serving fence even when spans is already empty so prior fence clears cleanly (`W2-09-S06-F07`),
                # while keeping the fence locked if ANY local passive-sync excision remains pending (`W3-04-S04-F03`)!
                dead_skills, dead_roles = self._cstar_dead_snapshot_locked()
                remaining_dead = [
                    sid
                    for sid in self._span_ranges
                    if sid in dead_skills or self._span_roles.get(sid, f"ttt_span:{sid}") in dead_roles
                ]
                pending_local = sorted(sid for sid in self._pending_excise_spans if sid in self._span_ranges)
                self._pending_excise_spans.intersection_update(self._span_ranges.keys())
                if not remaining_dead and not pending_local:
                    self._fenced_reason = None
                return 0
            # Keep pending receipt in `_span_ranges` and `_pending_excise_spans` and fence serving until `forest.erase` succeeds (`VF-0176`, `W3-04-S04-F03`)!
            self._pending_excise_spans.add(span_id)
            self._fenced_reason = prev_fence or f"EXCISE_IN_PROGRESS:{span_id}"
            try:
                visits = self.forest.erase(spans)
                if self._retain_audit_events:
                    for lo, hi in spans:
                        for pos in range(lo, hi):
                            if 0 <= pos < len(self._audit_events):
                                self._audit_events[pos] = None
                            self._erased_positions.add(pos)
                self._span_ranges.pop(span_id, None)
                self._span_roles.pop(span_id, None)
                self._pending_excise_spans.discard(span_id)
                # Never lift the serving fence while ANY previously failed tombstoned or passive-sync span stays un-erased (`B02-F18`, `W3-04-S04-F03`)!
                dead_skills, dead_roles = self._cstar_dead_snapshot_locked()
                remaining_dead = [
                    sid
                    for sid in self._span_ranges
                    if sid in dead_skills or self._span_roles.get(sid, f"ttt_span:{sid}") in dead_roles
                ]
                self._pending_excise_spans.intersection_update(self._span_ranges.keys())
                pending_all = sorted(set(remaining_dead) | self._pending_excise_spans)
                if pending_all:
                    self._fenced_reason = prev_fence or f"EXCISE_PENDING_DEAD_SPANS:{','.join(pending_all)}"
                else:
                    self._fenced_reason = None
                return visits
            except Exception as exc:
                self._fenced_reason = f"EXCISE_FAILED:{span_id}:{type(exc).__name__}"
                raise

    def excise_ranges(self, spans: Sequence[Tuple[int, int]]) -> int:
        """Excise explicit chronological `[lo, hi)` token intervals in `O(s log T)`."""
        with self._lock:
            self._assert_not_fenced()
            validated: List[Tuple[int, int]] = []
            for lo, hi in spans:
                lo_i, hi_i = integer(lo, 0, self.forest.n), integer(hi, 0, self.forest.n)
                require(lo_i <= hi_i)
                validated.append((lo_i, hi_i))
            visits = self.forest.erase(validated)
            if self._retain_audit_events:
                for lo_i, hi_i in validated:
                    for pos in range(lo_i, hi_i):
                        if 0 <= pos < len(self._audit_events):
                            self._audit_events[pos] = None
                        self._erased_positions.add(pos)
            return visits

    def serving_snapshot_bytes(self) -> bytes:
        """Export the `D_serve` `CTT1` binary snapshot (contains zero tree positions or tombstones)."""
        with self._lock:
            self._assert_not_fenced()
            self._sync_cstar_locked()
            return snapshot(self.forest.summary)

    def serving_snapshot_sha256(self) -> str:
        return hashlib.sha256(self.serving_snapshot_bytes()).hexdigest()

    def query_memory(self, h_query: np.ndarray, *, lift_to_d_model: bool = True) -> Optional[np.ndarray]:
        """Query the live `CTT1` snapshot; returns `None` (fail-closed `DENY`) if any active veto > 0."""
        snap = self.serving_snapshot_bytes()
        q_codes = self._project_and_quantize(h_query, self.proj_k).tolist()
        raw = predict_from_ctt1_snapshot(snap, q_codes)
        if raw == b"DENY":
            return None
        vals = np.frombuffer(raw, dtype="<f8").copy()
        if lift_to_d_model:
            return vals @ self.proj_v.T
        return vals

    def verify_hot_eq_cold(self, probe_queries: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Cold-replay ONLY non-erased stored events into a fresh `Forest` and verify bit-exact `CTT1` parity.

        Scope (`VF-0177`, `W11-A75-R2-F12`): certifies stored-event-level exact deletion (`Hot == Cold` on
        `CTT1` snapshots). When `retain_audit_events=False` and `forest.n > 0`, fails closed instead of
        comparing an empty replay against live events.
        """
        with self._lock:
            self._assert_not_fenced()
            self._sync_cstar_locked()
            hot_bytes = self.serving_snapshot_bytes()
            hot_sha = hashlib.sha256(hot_bytes).hexdigest()
            if not self._retain_audit_events and self.forest.n > 0:
                return {
                    "passed": False,
                    "verification_available": False,
                    "reason": "retain_audit_events=False; cold event replay unavailable",
                    "verification_scope": "stored_event_level_exact_ctt1",
                    "hot_ctt1_sha256": hot_sha,
                    "cold_ctt1_sha256": None,
                    "surviving_events": 0,
                    "erased_events": len(self._erased_positions),
                    "max_abs_query_diff": float("nan"),
                }
            cold_forest = Forest(self.d_key, self.d_val, capacity=self.forest.limit)
            survivors = 0
            for idx, ev in enumerate(self._audit_events):
                if ev is not None and idx not in self._erased_positions:
                    cold_forest.append(ev)
                    survivors += 1
            cold_bytes = snapshot(cold_forest.summary)
            cold_sha = hashlib.sha256(cold_bytes).hexdigest()
            max_diff = 0.0
            veto_parity = True
            if probe_queries is not None:
                pq = np.asarray(probe_queries, dtype=np.float64)
                require(pq.ndim == 2 and pq.shape[1] == self.d_model)
                for row in pq:
                    qc = self._project_and_quantize(row, self.proj_k).tolist()
                    hb = predict_from_ctt1_snapshot(hot_bytes, qc)
                    cb = predict_from_ctt1_snapshot(cold_bytes, qc)
                    if (hb == b"DENY") != (cb == b"DENY"):
                        veto_parity = False
                    elif hb != b"DENY":
                        hv = np.frombuffer(hb, dtype="<f8")
                        cv = np.frombuffer(cb, dtype="<f8")
                        max_diff = max(max_diff, float(np.max(np.abs(hv - cv))))
            passed = (hot_bytes == cold_bytes) and veto_parity and (max_diff == 0.0)
            return {
                "passed": passed,
                "verification_available": True,
                "verification_scope": "stored_event_level_exact_ctt1",
                "hot_ctt1_sha256": hot_sha,
                "cold_ctt1_sha256": cold_sha,
                "surviving_events": survivors,
                "erased_events": len(self._erased_positions),
                "max_abs_query_diff": max_diff,
            }
