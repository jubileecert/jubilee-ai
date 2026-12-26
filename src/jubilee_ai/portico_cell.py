# SPDX-License-Identifier: Apache-2.0
"""D06 PORTICO Cell fused with D05 SPLICE `O(log N)` compressed dual-tree deletion receipts.

Production Apache-2.0 implementation resolving both D06 hostile-audit bottlenecks:
  1. Replaces the uncompressed 128-level `O(128 N)` Merkle tree (`8,492 B` wire receipts)
     with `jubilee_ai.splice_radix` compressed `O(log N)` dual trees (`~1.1-1.4 KiB`
     Ed25519-signed dual-tree deletion receipts at `N = 2,000`).
  2. Eliminates per-write full-ledger `CStarTwoPhaseSemilattice.from_dict(s.ledger.to_dict())`
     deep copies by using lock-protected read-only pre-validation (`precheck_new_enrollment`),
     reducing SPLICE tree + ledger mutation cost to `O(batch * log N)` (while immutable
     `View.rows` snapshot publication performs a sorted tuple rebuild on enrollment and a
     linear `O(N)` filter on excision) and preserving strict atomic commit-or-rollback.
  3. Accelerates `PackedView.retrieve` dot products via exact IEEE-754 `binary64` BLAS DGEMV
     (since `|v_j|, |q_j| <= 32767` and `d <= 4096` implies `sum_j |v_j * q_j| <= 4096 * 32767^2
     = 4.397e12 < 2^53 = 9.007e15`, every intermediate partial sum is 0-ULP exact to `int64`!).

Formal Lean 4.36.0 lineage: `lean/JubileePorticoD06.lean` + `lean/JubileeSpliceD05.lean`.
Zero `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isqrt
from threading import RLock
from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from .audit_ledger import CStarTwoPhaseSemilattice
from .hybrid_memory import TwoWorldHybridMemory, tokenize_exact_bm25
from .splice_radix import (
    SpliceTree,
    build_dual_tree_deletion_proof,
    splice_key_from_bytes,
    splice_patch,
    splice_root,
    splice_tip,
    splice_tree_config,
    verify_dual_tree_deletion_proof,
)

M: int = 7
T: int = 4
B: int = 1
Q: int = 32767
WEIGHT: int = 1 << 24
TAU: int = 17 << 25
GAP: int = 1 << 22
PORTICO_SPLICE_DOMAIN_TAG: bytes = b"JUBILEE-PORTICO-SPLICE-V1\x00"


def check(ok: bool) -> None:
    """Fail-closed runtime invariant check (`python -O` safe)."""
    if not ok:
        raise ValueError("invalid PORTICO input")


def fixed(x: bytes, n: int) -> bytes:
    """Require exact `n`-byte `bytes` object."""
    check(type(x) is bytes and len(x) == n)
    return x


def u64(x: int) -> bytes:
    """Require unsigned 64-bit strict int and encode big-endian."""
    check(type(x) is int and 0 <= x < (1 << 64))
    return x.to_bytes(8, "big")


def field(x: str, cap: int) -> bytes:
    """Encode non-empty strict UTF-8 string up to `cap` bytes with 8-byte length prefix."""
    check(type(x) is str and 0 < len(x) <= cap)
    try:
        raw = x.encode("utf8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("invalid UTF-8 string") from exc
    check(len(raw) <= cap)
    return u64(len(raw)) + raw


def digest(*xs: bytes) -> bytes:
    """Domain-separated PORTICO SHA-256 digest."""
    return sha256(b"JUBILEE-D06-v1\0" + b"".join(xs)).digest()


PORTICO_BLOCKED_VALUE: bytes = digest(b"blocked")


def quantize(v: np.ndarray) -> Tuple[int, ...]:
    """Exact truncation toward zero for finite, nonzero binary16/32/64 vectors."""
    a = np.asarray(v)
    check(
        a.dtype.kind == "f"
        and a.itemsize in (2, 4, 8)
        and a.ndim == 1
        and 1 <= a.size <= 4096
        and bool(np.isfinite(a).all())
    )
    ratios = [float(x).as_integer_ratio() for x in a]
    den = max(t for _, t in ratios)
    z = [n * (den // t) for n, t in ratios]
    norm2 = sum(x * x for x in z)
    check(norm2 > 0)
    return tuple((-1 if x < 0 else 1) * isqrt((Q * x) ** 2 // norm2) for x in z)


def vector(v: Tuple[int, ...], d: int) -> np.ndarray:
    """Validate an integer quantized unit-ball vector of length `d` in `[-32767, 32767]`."""
    check(
        type(v) is tuple
        and len(v) == d
        and all(type(x) is int and -Q <= x <= Q for x in v)
    )
    check(0 < sum(x * x for x in v) <= Q * Q)
    return np.asarray(v, dtype="<i2")


@dataclass(frozen=True, slots=True)
class Policy:
    """Immutable cell policy binding tenant cell ID, pinned manifest, dimension, and radius."""

    cell: bytes       # 16-byte unique authenticated tenant/audience namespace
    manifest: bytes   # 32-byte pinned hash of tokenizer, model, roster and ACL
    dim: int
    radius: int = 1 << 20  # closed interval in integer score units

    def config(self) -> bytes:
        fixed(self.cell, 16)
        check(type(self.dim) is int and 1 <= self.dim <= 4096)
        check(type(self.radius) is int and 0 <= self.radius <= (1 << 31))
        return digest(
            b"C",
            fixed(self.manifest, 32),
            u64(self.dim),
            u64(self.radius),
            bytes([M, T, B]),
            u64(WEIGHT),
            u64(TAU),
            u64(GAP),
        )


def policy_tree_config_digest(p: Policy) -> bytes:
    """Cell-bound 32-byte SPLICE tree config digest isolating distinct tenant cells."""
    check(type(p) is Policy)
    return digest(b"T", fixed(p.cell, 16), p.config())


def portico_splice_key(key16: bytes) -> int:
    """Map a 16-byte PORTICO key to a uniform 256-bit SPLICE radix key."""
    return splice_key_from_bytes(fixed(key16, 16))


@dataclass(frozen=True, slots=True)
class Fact:
    """Authenticated fact record with quantized embedding and authority endorsement bitmask."""

    key: bytes                  # 128-bit opaque ID within cell
    text: str
    answer: str
    v: Tuple[int, ...]
    owners: int                 # verified authority endorsements (`0 < owners < 2^M`)
    prose: bool = True          # False for lookup-only material


@dataclass(frozen=True, slots=True)
class Entry:
    """Prepared canonical entry with tokenized BM25 term set and commitment digest."""

    fact: Fact
    terms: frozenset[str]
    commitment: bytes


def prepare(p: Policy, f: Fact) -> Entry:
    """Validate and prepare a `Fact` against `Policy`, computing its canonical 32-byte commitment."""
    check(type(p) is Policy and type(f) is Fact and type(f.owners) is int and 0 < f.owners < (1 << M))
    check(type(f.prose) is bool)
    raw = (
        fixed(f.key, 16)
        + field(f.text, 65536)
        + field(f.answer, 8192)
        + vector(f.v, p.dim).tobytes()
        + bytes([f.owners, int(f.prose)])
    )
    tokens = frozenset(tokenize_exact_bm25(f.text))
    check(0 < len(tokens) <= 8192)
    enc = b"".join(field(t, 262144) for t in sorted(tokens))
    return Entry(f, tokens, digest(b"V", p.cell, p.config(), raw, u64(len(tokens)), enc))


def decide(bounds: Sequence[Tuple[int, int, int]]) -> Tuple[str, int | None]:
    """Byzantine `M=7, T=4, B=1` certified interval quorum decision on `(lo, hi, endorsement_mask)`."""
    n = len(bounds)
    forced = [0] * n
    possible = [0] * n
    for lo, hi, mask in bounds:
        check(
            type(lo) is int
            and type(hi) is int
            and lo <= hi
            and type(mask) is int
            and 0 <= mask < (1 << M)
        )
    for j in range(M):
        idx = [i for i, (_, _, mask) in enumerate(bounds) if (mask >> j) & 1]
        if not idx:
            continue

        def top2(k: int) -> Tuple[int, int | None]:
            first = max(idx, key=lambda i: bounds[i][k])
            second = max((i for i in idx if i != first), key=lambda i: bounds[i][k], default=None)
            return first, second

        l1, l2 = top2(0)
        u1, u2 = top2(1)
        for i in idx:
            lo, hi, _ = bounds[i]
            other_u = u2 if i == u1 else u1
            other_l = l2 if i == l1 else l1
            if lo >= TAU and (other_u is None or lo >= bounds[other_u][1] + GAP):
                forced[i] += 1
            if hi >= TAU and (other_l is None or hi >= bounds[other_l][0] + GAP):
                possible[i] += 1
    for i, count in enumerate(forced):
        if count >= T + B:
            return "yes", i
    return ("no" if max(possible, default=0) + B < T else "uncertain"), None


@dataclass(frozen=True, slots=True)
class View:
    """Immutable `D_serve` read projection (contains ZERO audit ledger / tombstones)."""

    policy: Policy
    rows: Tuple[Entry, ...]
    live_root: bytes

    def lookup(self, key: bytes) -> str | None:
        """Exact `O(log N)` binary-search lookup by 16-byte key (requires `>= T + B` endorsements)."""
        fixed(key, 16)
        lo, hi = 0, len(self.rows)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.rows[mid].fact.key < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self.rows):
            f = self.rows[lo].fact
            if f.key == key and f.owners.bit_count() >= T + B:
                return f.answer
        return None

    def retrieve(self, text: str, q: Tuple[int, ...]) -> str | None:
        """Reference exact `int64` prose retrieval with Byzantine quorum arbitration."""
        field(text, 8192)
        terms = frozenset(tokenize_exact_bm25(text))
        check(len(terms) <= 2048)
        q64 = vector(q, self.policy.dim).astype(np.int64)
        rows = [r for r in self.rows if r.fact.prose]
        if not rows:
            return None
        a = np.asarray([r.fact.v for r in rows], dtype=np.int64)
        dots = a @ q64
        e = self.policy.radius
        intervals = []
        for r, dot in zip(rows, dots):
            s = int(dot) + WEIGHT * min(8, len(terms & r.terms))
            intervals.append((s - e, s + e, r.fact.owners))
        _, i = decide(intervals)
        return None if i is None else rows[i].fact.answer


@dataclass(frozen=True, slots=True, init=False)
class PackedView:
    """Derived immutable BLAS-accelerated cache built from one pinned `View`.

    Uses exact IEEE-754 `binary64` DGEMV (`mat_f64 @ q_f64`): since `|v_j|, |q_j| <= 32767`
    and `d <= 4096`, `sum_j |v_j * q_j| <= 4096 * 32767^2 = 4.397e12 < 2^53`, guaranteeing
    0-ULP bit-exact identity with `int64` arithmetic across all BLAS accumulation orders!
    """

    view: View
    rows: Tuple[Entry, ...]
    matrix: bytes
    masks: bytes
    _mat_f64: np.ndarray

    def __init__(self, view: View) -> None:
        check(type(view) is View)
        view.policy.config()
        rows = tuple(r for r in view.rows if r.fact.prose)
        n = len(rows)
        dim = view.policy.dim
        for r in rows:
            check(type(r.fact.owners) is int and 0 < r.fact.owners < (1 << M))
        if n > 0:
            mat_i16 = np.asarray([vector(r.fact.v, dim) for r in rows], dtype="<i2")
            raw_matrix = mat_i16.tobytes()
            mat_f64 = np.ascontiguousarray(mat_i16, dtype=np.float64)
        else:
            raw_matrix = b""
            mat_f64 = np.empty((0, dim), dtype=np.float64)
        mat_f64.setflags(write=False)

        object.__setattr__(self, "view", view)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "matrix", raw_matrix)
        object.__setattr__(self, "masks", bytes(r.fact.owners for r in rows))
        object.__setattr__(self, "_mat_f64", mat_f64)

    def lookup(self, key: bytes) -> str | None:
        """Delegate exact key lookup to the underlying pinned `View`."""
        return self.view.lookup(key)

    def retrieve(self, text: str, q: Tuple[int, ...]) -> str | None:
        """0-ULP exact `binary64` DGEMV prose retrieval matching `View.retrieve` identically."""
        field(text, 8192)
        terms = frozenset(tokenize_exact_bm25(text))
        check(len(terms) <= 2048)
        p = self.view.policy
        q_i16 = vector(q, p.dim)
        n = len(self.rows)
        if not n:
            return None
        q_f64 = np.ascontiguousarray(q_i16, dtype=np.float64)
        # Exact binary64 DGEMV: |sum_j v_j * q_j| <= sum_j |v_j * q_j| <= 4096 * 32767^2 < 2^53
        dots_f64 = self._mat_f64 @ q_f64
        scores = np.asarray(dots_f64, dtype=np.int64)
        scores = scores + np.fromiter(
            (WEIGHT * min(8, len(terms & r.terms)) for r in self.rows),
            dtype=np.int64,
            count=n,
        )
        masks = np.frombuffer(self.masks, dtype=np.uint8)
        votes: Dict[int, int] = {}
        absent = -(1 << 50)
        tau_r = TAU + p.radius
        gap_2r = GAP + 2 * p.radius
        for j in range(M):
            column = np.where(masks & (1 << j), scores, absent)
            i = int(column.argmax())
            best = int(column[i])
            column[i] = absent
            second = int(column.max())
            if best >= tau_r and best >= second + gap_2r:
                votes[i] = votes.get(i, 0) + 1
        for i, count in votes.items():
            if count >= T + B:
                return self.rows[i].fact.answer
        return None


@dataclass(frozen=True, slots=True)
class Head:
    """Monotonic dual-tree audit head `(seq, live_root, dead_root)`."""

    seq: int
    live: bytes
    dead: bytes

    def roots(self) -> bytes:
        return fixed(self.live, 32) + fixed(self.dead, 32)


def verify(
    p: Policy,
    old: Head,
    new: Head,
    key: bytes,
    value: bytes,
    pub: bytes,
    wire: bytes,
) -> bool:
    """Fail-closed offline verification of a compact `~1.1 KiB` SPLICE dual-tree deletion receipt.

    `old`, `new`, and `pub` MUST be pinned independently of `wire`.
    """
    try:
        check(type(p) is Policy and type(old) is Head and type(new) is Head)
        u64(old.seq)
        check(new.seq == old.seq + 1)
        fixed(key, 16)
        fixed(value, 32)
        fixed(pub, 32)
        cfg_d = policy_tree_config_digest(p)
        key_int = portico_splice_key(key)
        return verify_dual_tree_deletion_proof(
            wire,
            public_key=pub,
            expected_domain_tag=PORTICO_SPLICE_DOMAIN_TAG,
            expected_config_digest=cfg_d,
            expected_seq=new.seq,
            expected_old_live_root=old.live,
            expected_new_live_root=new.live,
            expected_old_dead_root=old.dead,
            expected_new_dead_root=new.dead,
            expected_key_int=key_int,
            expected_value_hash=value,
            blocked_value=PORTICO_BLOCKED_VALUE,
        )
    except (ValueError, TypeError, OverflowError):
        return False


@dataclass(frozen=True, slots=True)
class _State:
    view: View
    head: Head
    live_tree: SpliceTree
    dead_tree: SpliceTree


class PorticoCell:
    """Trusted single-writer PORTICO cell backed by `O(log N)` SPLICE dual trees and Sticky `C*`.

    - Lock-free immutable `View` snapshots (`snapshot()`) with zero audit/tombstone exposure.
    - `O(batch * log N)` enrollments and `O(log N)` signed deletions (zero `O(|C*|)` ledger copies).
    - Strict atomic commit-or-rollback on invalid inputs, duplicates, tombstones, or bad signers.
    """

    def __init__(self, policy: Policy) -> None:
        check(type(policy) is Policy)
        policy.config()
        self._lock = RLock()
        self._tree_cfg_digest = policy_tree_config_digest(policy)
        self._cfg_live = splice_tree_config(self._tree_cfg_digest, b"L")
        self._cfg_dead = splice_tree_config(self._tree_cfg_digest, b"D")
        self._ledger = CStarTwoPhaseSemilattice()
        self._live_map: Dict[bytes, Entry] = {}
        live_root = splice_root(self._cfg_live, None)
        dead_root = splice_root(self._cfg_dead, None)
        self._state = _State(
            view=View(policy, (), live_root),
            head=Head(0, live_root, dead_root),
            live_tree=None,
            dead_tree=None,
        )

    @property
    def live_tree_config(self) -> bytes:
        return self._cfg_live

    @property
    def dead_tree_config(self) -> bytes:
        return self._cfg_dead

    def snapshot(self) -> View:
        """Return the current immutable `D_serve` `View`."""
        with self._lock:
            return self._state.view

    def audit_head(self) -> Head:
        """Return the current monotonic dual-tree audit `Head`."""
        with self._lock:
            return self._state.head

    def enroll_fact(self, fact: Fact) -> None:
        """Atomically enroll a single authenticated `Fact`."""
        self.enroll_batch((fact,))

    def enroll_batch(self, facts: Tuple[Fact, ...]) -> None:
        """Atomically enroll a batch of `Fact`s: `O(batch * log N)` SPLICE tree patch,
        `O((N + batch) log(N + batch))` sorted immutable `View.rows` snapshot rebuild, zero `O(|C*|)` copy."""
        check(type(facts) is tuple and 0 < len(facts) <= 65536)
        with self._lock:
            s = self._state
            p = s.view.policy
            # 1) Pure validation & commitment preparation (zero state mutation)
            additions = tuple(prepare(p, f) for f in facts)

            # 2) Lock-protected read-only Sticky C* & intra-batch duplicate pre-validation
            seen_sids: set[str] = set()
            prepared_keys: list[Tuple[Entry, str, int]] = []
            for r in additions:
                sid = r.fact.key.hex()
                check(sid not in seen_sids)
                seen_sids.add(sid)
                ok_pre, _ = self._ledger.precheck_new_enrollment(sid, "d06/" + sid)
                check(ok_pre)
                prepared_keys.append((r, sid, portico_splice_key(r.fact.key)))

            # 3) Pure O(batch * log N) SPLICE tree patch & new Head/View build (zero mutation)
            delta = {ki: splice_tip(ki, r.commitment, 0) for r, _, ki in prepared_keys}
            new_live_tree = splice_patch(s.live_tree, delta)
            new_live_root = splice_root(self._cfg_live, new_live_tree)
            new_seq = s.head.seq + 1
            u64(new_seq)
            rows = tuple(sorted(s.view.rows + additions, key=lambda r: r.fact.key))
            new_head = Head(new_seq, new_live_root, s.head.dead)
            new_view = View(p, rows, new_live_root)

            # 4) All fallible checks succeeded -> commit O(batch) updates to C* & publish state
            for r, sid, _ in prepared_keys:
                admitted, _ = self._ledger.enroll(sid, "d06/" + sid)
                check(admitted)
                self._live_map[r.fact.key] = r
            self._state = _State(new_view, new_head, new_live_tree, s.dead_tree)

    def hot_excise(self, key: bytes, sign: Callable[[bytes], bytes], pub: bytes) -> bytes:
        """Atomically excise one live record (`O(log N)` SPLICE dual-tree update + `O(N)`
        immutable `View.rows` snapshot filter) and return its signed `~1.1 KiB` proof.

        Signer must be trusted, non-reentrant, and audit-only. Any invalid signature, absent key,
        tombstoned key, or re-entrant state modification rolls back with zero mutation.
        """
        fixed(key, 16)
        fixed(pub, 32)
        with self._lock:
            s = self._state
            p = s.view.policy
            sid = key.hex()
            entry = self._live_map.get(key)
            check(
                entry is not None
                and self._ledger.is_live(sid)
                and sid not in self._ledger.tombstoned_skills
            )
            val = entry.commitment
            ki = portico_splice_key(key)
            check(splice_root(self._cfg_live, s.live_tree) == s.head.live)
            check(splice_root(self._cfg_dead, s.dead_tree) == s.head.dead)

            new_seq = s.head.seq + 1
            u64(new_seq)
            envelope, new_live_tree, new_dead_tree = build_dual_tree_deletion_proof(
                config_digest=self._tree_cfg_digest,
                seq=new_seq,
                old_live_tree=s.live_tree,
                old_dead_tree=s.dead_tree,
                key_int=ki,
                signer=sign,
                public_key=pub,
                domain_tag=PORTICO_SPLICE_DOMAIN_TAG,
                blocked_value=PORTICO_BLOCKED_VALUE,
            )
            wire = envelope.to_bytes()
            new_head = Head(new_seq, envelope.new_live_root, envelope.new_dead_root)
            check(verify(p, s.head, new_head, key, val, pub, wire))
            # Re-entrancy guard: reject if untrusted/misbehaving signer mutated cell state
            check(self._state is s)

            # Commit O(1) ledger excision + publish new immutable snapshot atomically
            check(self._ledger.excise(sid))
            del self._live_map[key]
            rows = tuple(r for r in s.view.rows if r.fact.key != key)
            self._state = _State(View(p, rows, envelope.new_live_root), new_head, new_live_tree, new_dead_tree)
            return wire

    def compatibility_digest(self) -> str:
        """Reconstruct a clean legacy `TwoWorldHybridMemory` shadow solely for differential checks."""
        view = self.snapshot()
        model = TwoWorldHybridMemory(view.policy.dim)
        for r in view.rows:
            f = r.fact
            check(
                model.enroll_fact(
                    f.key.hex(),
                    f.text,
                    answer=f.answer,
                    embedding=np.asarray(f.v, dtype=np.int16),
                    role_key="d06/" + f.key.hex(),
                )
            )
        return model.canonical_digest()


# Backwards-compatible alias matching D06 reference module
Cell = PorticoCell

__all__ = [
    "B",
    "Cell",
    "Entry",
    "Fact",
    "GAP",
    "Head",
    "M",
    "PORTICO_BLOCKED_VALUE",
    "PORTICO_SPLICE_DOMAIN_TAG",
    "PackedView",
    "Policy",
    "PorticoCell",
    "Q",
    "T",
    "TAU",
    "View",
    "WEIGHT",
    "check",
    "decide",
    "digest",
    "field",
    "fixed",
    "policy_tree_config_digest",
    "portico_splice_key",
    "prepare",
    "quantize",
    "u64",
    "vector",
    "verify",
]
